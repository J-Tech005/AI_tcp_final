"""
train_model.py
---------------
Trains the Random Forest model that predicts fault-detection likelihood
for each test case, and trains a Logistic Regression baseline for the
dual-model comparison described in Chapter 3.

The model's predicted probability of fault detection is later used as
the prioritization score: tests with higher predicted probability of
catching a fault are run earlier.
"""

import os
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
DATA_PATH = os.path.join(BASE_DIR, "data", "tcp_dataset.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
RANDOM_SEED = 42

# Section 3.6 of the proposal specifies stratified k-fold (k=5) cross-
# validation over these hyperparameters, selecting the configuration with
# the highest mean AUC-ROC across folds. class_weight is fixed to
# "balanced" per the spec (it's the required setting, not a candidate to
# search over) to counteract the minority-class (fault) imbalance.
PARAM_GRID = {
    "n_estimators": [100, 200],
    "max_depth": [6, 10, None],
    "min_samples_split": [2, 5, 10],
}
CV_FOLDS = 5
MIN_ACCEPTABLE_AUC = 0.75  # per spec: widen the search if this isn't met

FEATURE_COLS = [
    "complexity",
    "avg_duration_sec",
    "coverage_pct",
    "exec_count_so_far",
    "hist_fail_rate",
    "builds_since_last_fail",
    "consecutive_passes",
]
TARGET_COL = "fault_detected"


def load_data():
    df = pd.read_csv(DATA_PATH)
    return df


def split_by_build(df: pd.DataFrame, test_builds_fraction: float = 0.2):
    """
    Time-aware split: train on earlier builds, test on the most recent builds.
    This is more realistic for CI/TCP than a random split, since in practice
    you're always prioritizing tests for a *future* build using *past* history.
    """
    max_build = df["build_id"].max()
    cutoff = int(max_build * (1 - test_builds_fraction))
    train_df = df[df["build_id"] <= cutoff]
    test_df = df[df["build_id"] > cutoff]
    return train_df, test_df


def evaluate(model, X_test, y_test, name: str) -> dict:
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]
    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds, zero_division=0),
        "recall": recall_score(y_test, preds, zero_division=0),
        "f1": f1_score(y_test, preds, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probs),
    }
    return metrics


def tune_random_forest(X_train, y_train, param_grid=None, cv_folds: int = CV_FOLDS):
    """
    Stratified k-fold (k=5) grid search over Random Forest hyperparameters,
    selecting the configuration with the highest mean AUC-ROC across folds
    — per Section 3.6 of the proposal. Returns (best_model, cv_results_df).

    min_samples_leaf=5 is kept fixed (not searched) as a light guard against
    overfitting to single noisy leaves; class_weight is fixed to "balanced"
    per spec. If no configuration reaches MIN_ACCEPTABLE_AUC, the grid is
    automatically widened once and re-searched, matching the retry loop
    described in the proposal's Section 3.4.4 activity diagram.
    """
    param_grid = param_grid or PARAM_GRID
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_SEED)

    base_estimator = RandomForestClassifier(
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=RANDOM_SEED,
        n_jobs=1,  # kept single-threaded per fit; GridSearchCV parallelizes
                   # across folds/configs instead — running both in parallel
                   # oversubscribes CPU cores and makes the search slower,
                   # not faster, especially with n_estimators=300+ candidates
    )

    search = GridSearchCV(
        base_estimator, param_grid,
        scoring="roc_auc", cv=cv, n_jobs=-1, refit=True,
    )

    t0 = time.time()
    search.fit(X_train, y_train)
    elapsed = time.time() - t0

    cv_results = pd.DataFrame(search.cv_results_)
    cv_results = cv_results[[c for c in cv_results.columns if c.startswith("param_")]
                             + ["mean_test_score", "std_test_score", "rank_test_score"]]
    cv_results = cv_results.sort_values("rank_test_score")

    print(f"\n=== Grid search: {len(search.cv_results_['params'])} configurations x "
          f"{cv_folds}-fold CV ({elapsed:.1f}s) ===")
    print(f"Best CV mean AUC-ROC: {search.best_score_:.4f}")
    print(f"Best params: {search.best_params_}")

    if search.best_score_ < MIN_ACCEPTABLE_AUC:
        print(f"\nBest CV AUC ({search.best_score_:.4f}) is below the {MIN_ACCEPTABLE_AUC} "
              f"threshold — widening the search space and retrying, per Section 3.6.")
        widened_grid = {
            "n_estimators": [200, 300],
            "max_depth": [10, 14, None],
            "min_samples_split": [2, 5],
        }
        cv2 = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_SEED)
        search2 = GridSearchCV(base_estimator, widened_grid, scoring="roc_auc", cv=cv2, n_jobs=-1, refit=True)
        search2.fit(X_train, y_train)
        if search2.best_score_ > search.best_score_:
            search = search2
            cv_results = pd.DataFrame(search.cv_results_)
            cv_results = cv_results[[c for c in cv_results.columns if c.startswith("param_")]
                                     + ["mean_test_score", "std_test_score", "rank_test_score"]]
            cv_results = cv_results.sort_values("rank_test_score")
            print(f"Widened search improved best CV AUC to {search.best_score_:.4f}.")

    # The search itself is single-threaded per fit (n_jobs=1 above) so that
    # GridSearchCV's own parallelism across folds/configs isn't oversubscribed.
    # But the model that gets saved and reused for *inference* is a different
    # story: at prediction time (scoring a company's uploaded suite in the
    # dashboard, however large) there's no outer parallelism to conflict
    # with, so switch the winning estimator to use all cores for predict/
    # predict_proba going forward.
    search.best_estimator_.n_jobs = -1
    return search.best_estimator_, cv_results


def main():
    df = load_data()
    train_df, test_df = split_by_build(df)

    X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL]
    X_test, y_test = test_df[FEATURE_COLS], test_df[TARGET_COL]

    print(f"Train records: {len(X_train)} (builds 1-{train_df['build_id'].max()})")
    print(f"Test records:  {len(X_test)} (builds {test_df['build_id'].min()}-{test_df['build_id'].max()})")

    # ---- Random Forest (primary model), tuned via stratified 5-fold CV ----
    rf_model, cv_results = tune_random_forest(X_train, y_train)
    rf_metrics = evaluate(rf_model, X_test, y_test, "Random Forest")
    cv_results.to_csv(f"{MODEL_DIR}/rf_hyperparameter_search.csv", index=False)

    # ---- Logistic Regression (baseline for dual-model comparison) ----
    lr_model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_SEED,
    )
    lr_model.fit(X_train, y_train)
    lr_metrics = evaluate(lr_model, X_test, y_test, "Logistic Regression")

    results_df = pd.DataFrame([rf_metrics, lr_metrics]).set_index("model")
    print("\n=== Model Comparison ===")
    print(results_df.round(4).to_string())

    # Feature importances (RF)
    importances = pd.Series(rf_model.feature_importances_, index=FEATURE_COLS)
    importances = importances.sort_values(ascending=False)
    print("\n=== Random Forest Feature Importances ===")
    print(importances.round(4).to_string())

    # Persist models + test set for downstream APFDc/SHAP/dashboard use
    joblib.dump(rf_model, f"{MODEL_DIR}/rf_model.joblib")
    joblib.dump(lr_model, f"{MODEL_DIR}/lr_model.joblib")
    test_df.to_csv(f"{MODEL_DIR}/test_set.csv", index=False)
    results_df.to_csv(f"{MODEL_DIR}/model_comparison.csv")
    importances.to_csv(f"{MODEL_DIR}/feature_importances.csv")

    if rf_metrics["roc_auc"] >= MIN_ACCEPTABLE_AUC:
        print(f"\nHeld-out test AUC-ROC {rf_metrics['roc_auc']:.4f} meets the "
              f"{MIN_ACCEPTABLE_AUC} acceptance threshold from Section 3.6 — model accepted for deployment.")
    else:
        print(f"\nWARNING: held-out test AUC-ROC {rf_metrics['roc_auc']:.4f} is BELOW the "
              f"{MIN_ACCEPTABLE_AUC} threshold from Section 3.6. Per spec this model should not "
              f"be deployed as-is — consider revisiting feature engineering or widening the search further.")

    print(f"\nModels and results saved to: {MODEL_DIR}")
    print(f"Hyperparameter search report: {MODEL_DIR}/rf_hyperparameter_search.csv")


if __name__ == "__main__":
    main()
