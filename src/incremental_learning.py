"""
incremental_learning.py
------------------------
Handles company-uploaded test suites: validates/maps columns, ranks tests
using the current model, appends labeled data to a persistent training
pool, and retrains the Random Forest (+ Logistic Regression baseline)
when enough new labeled data has accumulated.

Design decisions (know these for your defense):

1. RANKING vs RETRAINING are separate concerns.
   - Any uploaded suite can be RANKED immediately, labeled or not, because
     ranking only needs the model's predict_proba, not ground truth.
   - Only uploads that include a real `fault_detected` column can be used
     to RETRAIN, because you need ground truth to supervise learning.

2. RETRAINING IS GATED, not automatic on every single upload.
   Blindly retraining on every upload is risky: a small or unrepresentative
   batch (e.g. one build where nothing failed) can skew the model. Instead,
   new labeled rows accumulate in a persistent pool, and retraining is
   triggered only once MIN_NEW_LABELED_ROWS have arrived since the last
   retrain. This is a simple but defensible safeguard against silent
   model degradation from low-quality or tiny uploads.

3. MODEL VERSIONING. Every retrain saves a new timestamped model file
   AND overwrites the "active" model only if the new model's ROC-AUC
   on a held-out slice is not worse than the previous one by more than
   a small tolerance. This prevents a bad retrain from silently replacing
   a working model. Old versions are kept so you can roll back.
"""

import os
import json
import shutil
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data")
VERSIONS_DIR = os.path.join(MODEL_DIR, "versions")
UPLOADS_LOG_PATH = os.path.join(DATA_DIR, "uploaded_suites_log.csv")
TRAINING_POOL_PATH = os.path.join(DATA_DIR, "training_pool.csv")
RETRAIN_STATE_PATH = os.path.join(MODEL_DIR, "retrain_state.json")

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
REQUIRED_COLS = FEATURE_COLS  # target is optional at upload time


def patch_sklearn_compat(model):
    """
    Repair attributes that scikit-learn has renamed/removed across versions
    on a model object that was pickled (joblib.dump) under a DIFFERENT
    scikit-learn version than is currently installed.

    Concretely, this project hit: a LogisticRegression pickled under one
    sklearn version, loaded under another, raising
    `AttributeError: 'LogisticRegression' object has no attribute 'multi_class'`
    from inside predict()/predict_proba() — because that internal attribute
    was renamed/dropped between versions, so an object pickled on one side
    of the change is simply missing it on the other side. This is *not*
    something a bad upload or bad data can trigger; it is purely a
    train-time-vs-load-time sklearn version mismatch (see the note in
    requirements.txt: re-run train_model.py after bumping scikit-learn).

    This patch is a defensive belt-and-suspenders fix so a version drift
    like that degrades gracefully instead of breaking every feature that
    touches the Logistic Regression baseline (APFDc evaluation, business-
    impact summaries, model comparison) — it restores just enough of the
    expected attribute surface for predict()/predict_proba() to run, using
    the same default scikit-learn itself would use for a freshly-created
    model. It does not change what the model predicts.
    """
    defaults = {
        "multi_class": "auto",
        "l1_ratio": None,
        "n_iter_": np.array([0]),
    }
    for attr, default in defaults.items():
        if not hasattr(model, attr):
            try:
                setattr(model, attr, default)
            except Exception:
                pass
    return model


def load_model_safe(path):
    """joblib.load a model and immediately apply patch_sklearn_compat — the
    one place every part of the app should load a model from, so this
    protection can't be accidentally skipped at a new call site."""
    return patch_sklearn_compat(joblib.load(path))
ID_COLS = ["test_id", "build_id"]  # optional identifiers; synthesized if absent

MIN_NEW_LABELED_ROWS = 30       # retrain only after this many new labeled rows accumulate
AUC_REGRESSION_TOLERANCE = 0.02  # allow tiny noise; don't replace active model if it's meaningfully worse
RANDOM_SEED = 42

os.makedirs(VERSIONS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Column mapping / validation
# ---------------------------------------------------------------------------

def suggest_column_mapping(uploaded_columns: list[str]) -> dict:
    """
    Best-effort auto-mapping from a company's raw column names to our
    expected feature names, using simple substring/keyword matching.
    Returns a dict {expected_feature: best_guess_uploaded_column_or_None}.
    The UI should let the user confirm/override every guess — never trust
    this blindly, since a wrong mapping silently corrupts the model.
    """
    guesses = {
        "complexity": ["complexity", "cyclomatic", "loc"],
        "avg_duration_sec": ["duration", "time", "runtime", "exec_time"],
        "coverage_pct": ["coverage", "cov"],
        "exec_count_so_far": ["exec_count", "run_count", "executions", "times_run", "timesrun", "run count"],
        "hist_fail_rate": ["fail_rate", "failure_rate", "hist_fail", "failurerate"],
        "builds_since_last_fail": ["since_last_fail", "last_fail", "builds_since", "sincelastfail"],
        "consecutive_passes": ["consecutive_pass", "pass_streak", "consec_pass", "passstreak"],
        TARGET_COL: ["fault_detected", "failed", "status", "result", "outcome"],
        "test_id": ["test_id", "testid", "test case", "testcase", "tc_id", "test_name", "name"],
        "build_id": ["build_id", "buildid", "build", "run_id", "runid", "ci_run"],
    }

    mapping = {}
    used_columns = set()  # once a column is claimed, don't let a later/more-generic keyword steal it
    lower_cols = {c.lower(): c for c in uploaded_columns}
    # normalize by also stripping underscores/spaces for a second matching pass
    norm_cols = {c.lower().replace("_", "").replace(" ", ""): c for c in uploaded_columns}

    for expected, keywords in guesses.items():
        match = None
        for kw in keywords:
            kw_norm = kw.replace("_", "").replace(" ", "")
            for lc, original in lower_cols.items():
                if original in used_columns:
                    continue
                if kw in lc:
                    match = original
                    break
            if match:
                break
            for nc, original in norm_cols.items():
                if original in used_columns:
                    continue
                if kw_norm in nc:
                    match = original
                    break
            if match:
                break
        mapping[expected] = match
        if match:
            used_columns.add(match)
    return mapping


def find_mapping_conflicts(mapping: dict) -> dict:
    """
    Detect the same raw column assigned to more than one expected field
    (e.g. someone maps both `hist_fail_rate` and `consecutive_passes` to the
    same "failures" column by mistake). Left unchecked, pandas .rename()
    would silently produce duplicate-named columns and later selections
    like df[FEATURE_COLS] would grab the wrong one — a corruption that's
    invisible until the model quietly mispredicts. Returns
    {raw_col: [expected_fields...]} for every raw column claimed twice.
    """
    claims: dict = {}
    for expected, raw in mapping.items():
        if raw is None:
            continue
        claims.setdefault(raw, []).append(expected)
    return {raw: fields for raw, fields in claims.items() if len(fields) > 1}


def apply_mapping(raw_df: pd.DataFrame, mapping: dict) -> tuple[pd.DataFrame, list[str]]:
    """
    Rename raw_df's columns according to mapping ({expected: raw_col_or_None}).
    Returns (mapped_df, missing_required_features).
    """
    rename_map = {raw: expected for expected, raw in mapping.items() if raw is not None}
    mapped_df = raw_df.rename(columns=rename_map)

    missing = [f for f in REQUIRED_COLS if f not in mapped_df.columns]
    return mapped_df, missing


# ---------------------------------------------------------------------------
# Robustness helpers — so an upload with messy real-world data (text where a
# number is expected, "Pass"/"Fail" instead of 0/1, stray whitespace, mixed
# encodings, etc.) degrades gracefully instead of crashing or silently
# producing garbage predictions.
# ---------------------------------------------------------------------------

def coerce_feature_columns(df: pd.DataFrame, feature_cols: list[str] = None) -> pd.DataFrame:
    """
    Force every feature column to numeric, no matter what a company's export
    put in it (currency symbols, thousands separators, stray text, blanks).
    Anything that can't be parsed becomes NaN, and NaNs are filled with that
    column's median — falling back to 0 only if an entire column is
    unparseable (e.g. it was mapped to the wrong raw column entirely).
    This is what lets "any testcase no matter how complex" — arbitrary,
    inconsistently-formatted company data — flow through the same
    prioritization/APFDc/SHAP pipeline as the clean synthetic dataset.
    """
    feature_cols = feature_cols or FEATURE_COLS
    df = df.copy()
    for col in feature_cols:
        if col not in df.columns:
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            cleaned = (
                df[col].astype(str)
                .str.replace(r"[^\d\.\-eE]", "", regex=True)  # strip $, %, commas, units, etc.
                .replace("", np.nan)
            )
            df[col] = pd.to_numeric(cleaned, errors="coerce")
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        median = df[col].median(skipna=True)
        fill_value = median if pd.notna(median) else 0.0
        df[col] = df[col].fillna(fill_value)
    return df


_LABEL_TRUE = {  # values meaning "a fault WAS detected" (fault_detected = 1)
    "1", "1.0", "true", "t", "yes", "y", "fail", "failed", "failure",
    "error", "broken", "defect", "bug", "ko",
}
_LABEL_FALSE = {  # values meaning "no fault" (fault_detected = 0)
    "0", "0.0", "false", "f", "no", "n", "pass", "passed", "success",
    "ok ", "ok", "green", "clean",
}


def normalize_label_column(series: pd.Series) -> pd.Series:
    """
    Map a company's raw result/outcome column onto the 0/1 fault_detected
    convention this system expects, whatever vocabulary they used
    (Pass/Fail, True/False, OK/KO, Success/Error, 1/0, ...). Values that
    don't match any known vocabulary are left as NaN (excluded from
    scoring/training) rather than silently guessed. This is what lets
    has_labels detection work correctly on real QA exports instead of only
    on data that already happens to use exactly "0"/"1".
    """
    def _map_one(v):
        if pd.isna(v):
            return np.nan
        s = str(v).strip().lower()
        if s in _LABEL_TRUE:
            return 1
        if s in _LABEL_FALSE:
            return 0
        try:
            f = float(s)
            if f in (0.0, 1.0):
                return int(f)
        except ValueError:
            pass
        return np.nan

    return series.map(_map_one)


def ensure_ids(mapped_df: pd.DataFrame) -> pd.DataFrame:
    """
    Guarantee a test_id and build_id column exist, synthesizing them if the
    company file didn't provide/map one. This keeps prioritization, APFDc
    evaluation, and SHAP local explanations working on any uploaded suite,
    regardless of whether it looks like our internal dataset.
    """
    df = mapped_df.copy()
    if "test_id" not in df.columns:
        df.insert(0, "test_id", [f"TC_UPLOAD_{i + 1:04d}" for i in range(len(df))])
    if "build_id" not in df.columns:
        # No build column supplied -> treat the whole suite as a single build/batch
        df["build_id"] = 1
    return df


# ---------------------------------------------------------------------------
# Ranking (works regardless of whether labels are present)
# ---------------------------------------------------------------------------

def rank_suite(mapped_df: pd.DataFrame, rf_model) -> pd.DataFrame:
    """Score and rank an uploaded (mapped) test suite using the current model."""
    # coerce_feature_columns handles arbitrary messy input (text, currency
    # symbols, blanks, wrong dtypes) — not just plain NaNs — so a suite of
    # any complexity/format still produces a valid, complete ranking.
    coerced = coerce_feature_columns(mapped_df, FEATURE_COLS)
    X = coerced[FEATURE_COLS]

    result = mapped_df.copy()
    result[FEATURE_COLS] = coerced[FEATURE_COLS]
    result["fault_probability"] = rf_model.predict_proba(X)[:, 1]
    result["cost_aware_score"] = result["fault_probability"] / result["avg_duration_sec"].replace(0, np.nan)
    result["cost_aware_score"] = result["cost_aware_score"].fillna(result["fault_probability"])

    ranked = result.sort_values("cost_aware_score", ascending=False).reset_index(drop=True)
    ranked.index = ranked.index + 1
    ranked.index.name = "Priority Rank"
    return ranked


# ---------------------------------------------------------------------------
# Persistent storage of every uploaded suite
# ---------------------------------------------------------------------------

def log_upload(mapped_df: pd.DataFrame, filename: str, has_labels: bool) -> None:
    """Append a record of this upload to a running log (audit trail)."""
    entry = pd.DataFrame([{
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "filename": filename,
        "n_rows": len(mapped_df),
        "has_labels": has_labels,
    }])
    if os.path.exists(UPLOADS_LOG_PATH):
        entry.to_csv(UPLOADS_LOG_PATH, mode="a", header=False, index=False)
    else:
        entry.to_csv(UPLOADS_LOG_PATH, index=False)


def append_to_training_pool(mapped_df: pd.DataFrame) -> int:
    """
    Append rows that have valid labels to the persistent training pool.
    Returns the number of rows actually added.
    """
    if TARGET_COL not in mapped_df.columns:
        return 0

    labeled = mapped_df.copy()
    labeled[TARGET_COL] = normalize_label_column(labeled[TARGET_COL])
    labeled = labeled.dropna(subset=[TARGET_COL])
    labeled[TARGET_COL] = labeled[TARGET_COL].astype(int)
    if labeled.empty:
        return 0

    labeled = coerce_feature_columns(labeled, FEATURE_COLS)
    keep_cols = FEATURE_COLS + [TARGET_COL]
    labeled = labeled[keep_cols]

    if os.path.exists(TRAINING_POOL_PATH):
        labeled.to_csv(TRAINING_POOL_PATH, mode="a", header=False, index=False)
    else:
        labeled.to_csv(TRAINING_POOL_PATH, index=False)

    return len(labeled)


# ---------------------------------------------------------------------------
# Retrain state tracking (how many new rows since last retrain)
# ---------------------------------------------------------------------------

def _load_retrain_state() -> dict:
    if os.path.exists(RETRAIN_STATE_PATH):
        with open(RETRAIN_STATE_PATH) as f:
            return json.load(f)
    return {"rows_at_last_retrain": 0, "last_retrain_time": None, "active_model_auc": None}


def _save_retrain_state(state: dict) -> None:
    with open(RETRAIN_STATE_PATH, "w") as f:
        json.dump(state, f, indent=2)


def rows_since_last_retrain() -> int:
    if not os.path.exists(TRAINING_POOL_PATH):
        return 0
    total_rows = sum(1 for _ in open(TRAINING_POOL_PATH)) - 1  # minus header
    state = _load_retrain_state()
    return max(0, total_rows - state["rows_at_last_retrain"])


# ---------------------------------------------------------------------------
# Guarded retraining
# ---------------------------------------------------------------------------

def maybe_retrain(force: bool = False) -> dict:
    """
    Retrain if enough new labeled data has accumulated (or if force=True).
    Only replaces the ACTIVE model if the new model isn't meaningfully
    worse than the current active one on a held-out split.

    Returns a status dict describing what happened, always including
    'retrained' (bool) and human-readable 'message'.
    """
    new_rows = rows_since_last_retrain()

    if not force and new_rows < MIN_NEW_LABELED_ROWS:
        return {
            "retrained": False,
            "message": f"Only {new_rows} new labeled rows since last retrain "
                       f"(need {MIN_NEW_LABELED_ROWS}). Skipping retrain.",
            "new_rows": new_rows,
        }

    if not os.path.exists(TRAINING_POOL_PATH):
        return {"retrained": False, "message": "No training pool exists yet.", "new_rows": 0}

    pool_df = pd.read_csv(TRAINING_POOL_PATH)
    if len(pool_df) < 40:
        return {
            "retrained": False,
            "message": f"Training pool only has {len(pool_df)} rows total; "
                       f"need at least 40 to retrain safely.",
            "new_rows": new_rows,
        }

    # combine with original synthetic dataset's features so the model doesn't
    # "forget" the patterns it originally learned (avoids catastrophic forgetting
    # from a small new batch)
    original_path = os.path.join(DATA_DIR, "tcp_dataset.csv")
    if os.path.exists(original_path):
        original_df = pd.read_csv(original_path)[FEATURE_COLS + [TARGET_COL]]
        combined_df = pd.concat([original_df, pool_df], ignore_index=True)
    else:
        combined_df = pool_df

    X = combined_df[FEATURE_COLS]
    y = combined_df[TARGET_COL]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )

    new_rf = RandomForestClassifier(
        n_estimators=200, max_depth=10, min_samples_leaf=5,
        class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1,
    )
    new_rf.fit(X_train, y_train)
    new_auc = roc_auc_score(y_test, new_rf.predict_proba(X_test)[:, 1])

    new_lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED)
    new_lr.fit(X_train, y_train)

    state = _load_retrain_state()
    active_auc = state.get("active_model_auc")

    # always save this candidate as a timestamped version (audit trail / rollback)
    version_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    version_path = os.path.join(VERSIONS_DIR, f"rf_model_{version_tag}.joblib")
    joblib.dump(new_rf, version_path)

    accepted = active_auc is None or (new_auc >= active_auc - AUC_REGRESSION_TOLERANCE)

    if accepted:
        joblib.dump(new_rf, os.path.join(MODEL_DIR, "rf_model.joblib"))
        joblib.dump(new_lr, os.path.join(MODEL_DIR, "lr_model.joblib"))
        state["active_model_auc"] = new_auc

    state["rows_at_last_retrain"] = len(pool_df)
    state["last_retrain_time"] = datetime.now().isoformat(timespec="seconds")
    _save_retrain_state(state)

    message = (
        f"Retrained on {len(combined_df)} total rows ({new_rows} new). "
        f"New model ROC-AUC: {new_auc:.4f}"
        + (f" (previous active: {active_auc:.4f}). " if active_auc is not None else ". ")
    )
    if accepted:
        message += "New model ACCEPTED and is now active."
    else:
        message += (
            f"New model REJECTED (would have regressed AUC by more than "
            f"{AUC_REGRESSION_TOLERANCE}); previous active model kept. "
            f"Candidate saved for inspection at {version_path}."
        )

    return {
        "retrained": True,
        "accepted": accepted,
        "message": message,
        "new_auc": new_auc,
        "previous_auc": active_auc,
        "new_rows": new_rows,
        "total_pool_rows": len(pool_df),
        "version_path": version_path,
    }
