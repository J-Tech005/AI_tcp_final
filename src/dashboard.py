"""
dashboard.py
------------
Streamlit dashboard for the AI-Driven Test Case Prioritization system.

Run locally with:
    pip install streamlit
    streamlit run src/dashboard.py

Workflow (this is the point of the app):
  1. A company uploads their test suite on the landing page ("Upload
     Company Suite").
  2. That upload is analyzed immediately: prioritized execution order,
     model comparison (RF vs LR), APFDc/APFD/TTFF effectiveness, and SHAP
     explainability are all computed *for that suite specifically*.
  3. Every other tab (Overview, Prioritization, Model Comparison, APFDc
     Evaluation, Explainability) then displays those results first, with
     the original demo dataset kept available underneath for reference.
  4. Saving the suite appends its labeled rows to the persistent training
     pool (visible in Overview) and checks whether enough new data has
     accumulated to retrain the model (guarded, see incremental_learning.py).
"""

import os
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# Paths are relative to this file's location, so the project works no
# matter where it's placed on disk (sandbox, your PC, anyone else's PC).
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import incremental_learning as il
import apfdc_eval as ae
import shap_explain as se

FEATURE_COLS = il.FEATURE_COLS
TARGET_COL = il.TARGET_COL

st.set_page_config(page_title="AI Driven Test Case Prioritization", layout="wide")


@st.cache_resource
def load_models():
    rf_model = il.load_model_safe(f"{MODEL_DIR}/rf_model.joblib")
    lr_model = il.load_model_safe(f"{MODEL_DIR}/lr_model.joblib")
    return rf_model, lr_model


@st.cache_resource
def get_shap_explainer(_rf_model):
    """
    Cached across the whole Streamlit session. Building a TreeExplainer
    walks every tree in the forest — expensive to do more than once.
    Leading underscore on the arg tells Streamlit not to try to hash the
    model object itself (it hashes the *cache key*, which here is just
    "this function, called with whatever model was loaded this session").
    """
    return se.build_explainer(_rf_model)


METADATA_COLS = ["company_name", "project_name", "module", "feature", "requirement_id",
                  "test_case_id", "test_name"]
BUILD_METADATA_COLS = ["build_version", "sprint", "regression_cycle"]


@st.cache_data
def load_data():
    full_df = pd.read_csv(f"{DATA_DIR}/tcp_dataset.csv")
    test_df = pd.read_csv(f"{MODEL_DIR}/test_set.csv")
    comparison_df = pd.read_csv(f"{MODEL_DIR}/model_comparison.csv", index_col=0)
    importances_df = pd.read_csv(f"{MODEL_DIR}/feature_importances.csv", index_col=0)

    # test_set.csv was saved at training time, before the metadata layer
    # existed. Attach the same context columns to it here (pure lookup by
    # test_id/build_id, no re-splitting, no retraining) so the demo
    # Prioritization tab can show and filter by company/project/module.
    has_meta = all(c in full_df.columns for c in METADATA_COLS)
    if has_meta and not all(c in test_df.columns for c in METADATA_COLS):
        test_meta = full_df[["test_id"] + METADATA_COLS].drop_duplicates("test_id")
        build_meta = full_df[["build_id"] + BUILD_METADATA_COLS].drop_duplicates("build_id")
        test_df = test_df.merge(test_meta, on="test_id", how="left")
        test_df = test_df.merge(build_meta, on="build_id", how="left")

    return full_df, test_df, comparison_df, importances_df


def safe_evaluate(model, X, y, name: str) -> dict:
    """Like train_model.evaluate, but never crashes on small/single-class
    uploaded suites (roc_auc_score requires both classes to be present)."""
    preds = model.predict(X)
    metrics = {
        "model": name,
        "accuracy": accuracy_score(y, preds),
        "precision": precision_score(y, preds, zero_division=0),
        "recall": recall_score(y, preds, zero_division=0),
        "f1": f1_score(y, preds, zero_division=0),
    }
    # predict_proba isn't reliable across sklearn version mismatches or
    # some fitted model configurations, so guard it.
    try:
        probs = model.predict_proba(X)[:, 1]
        try:
            metrics["roc_auc"] = roc_auc_score(y, probs)
        except ValueError:
            metrics["roc_auc"] = float("nan")
    except Exception:
        metrics["roc_auc"] = float("nan")
    return metrics



def analyze_suite(mapped_df: pd.DataFrame, rf_model, lr_model, *, compute_shap: bool = True,
                   shap_sample_n: int = 150, explainer=None) -> dict:

    """
    Run the full analysis pipeline on an uploaded (mapped) suite:
    prioritized ranking, model comparison, APFDc/APFD/TTFF, and SHAP.
    Returns a dict of results; parts that can't be computed (e.g. no
    labels) come back as None with a human-readable reason.
    """
    df = il.ensure_ids(mapped_df)
    results = {"n_rows": len(df)}

    # ---- 1. Prioritized ranking (always possible, labels or not) ----
    # rank_suite coerces messy/mixed-type feature columns internally, so this
    # works regardless of how "complex" or inconsistently formatted the
    # uploaded suite's data is.
    ranked = il.rank_suite(df, rf_model)
    results["ranked_df"] = ranked

    # Normalize whatever vocabulary the company used for outcomes
    # (Pass/Fail, True/False, OK/KO, 1/0, ...) onto 0/1 before checking for
    # labels — a raw isin([0, 1]) check would silently treat a suite that
    # uses "Pass"/"Fail" text as unlabeled.
    normalized_target = (
        il.normalize_label_column(df[TARGET_COL]) if TARGET_COL in df.columns else None
    )
    has_labels = normalized_target is not None and normalized_target.notna().any()
    results["has_labels"] = has_labels

    if not has_labels:
        results["model_comparison_df"] = None
        results["model_comparison_note"] = (
            "No fault/result column was mapped, so model comparison can't be scored "
            "against ground truth for this suite — showing the ranking only."
        )
        results["apfdc_summary"] = None
        results["apfdc_per_build"] = None
        results["apfdc_note"] = (
            "APFDc/APFD/TTFF need a real fault outcome to measure against — "
            "map a result column to see this for your suite."
        )
    else:
        labeled = df.copy()
        labeled[TARGET_COL] = normalized_target
        labeled = labeled.dropna(subset=[TARGET_COL])
        labeled[TARGET_COL] = labeled[TARGET_COL].astype(int)
        # Coerce feature columns too — a labeled suite can be just as messy
        # (text, currency symbols, blanks) as an unlabeled one.
        labeled = il.coerce_feature_columns(labeled, FEATURE_COLS)

        # ---- 2. Model comparison on the uploaded suite's labeled rows ----
        X_lab = labeled[FEATURE_COLS]
        y_lab = labeled[TARGET_COL]
        rf_metrics = safe_evaluate(rf_model, X_lab, y_lab, "Random Forest")
        lr_metrics = safe_evaluate(lr_model, X_lab, y_lab, "Logistic Regression")
        comp_df = pd.DataFrame([rf_metrics, lr_metrics]).set_index("model")
        results["model_comparison_df"] = comp_df
        results["model_comparison_note"] = (
            f"Computed on {len(labeled)} labeled rows from this suite. Small samples make "
            "these numbers noisy — treat as indicative, not definitive."
            if len(labeled) < 50 else None
        )

        # ---- 3. APFDc / APFD / TTFF, grouped by build_id (or one batch) ----
        # score_suite() runs the models ONCE across the whole suite; grouping
        # happens on the already-scored rows, so this stays fast no matter
        # how many builds/batches a complex suite is split into (see
        # apfdc_eval.score_suite's docstring for why that matters).
        try:
            scored = ae.score_suite(labeled, rf_model, lr_model)
            per_build_results = []
            for build_id, build_df in scored.groupby("build_id"):
                if build_df["fault_detected"].sum() == 0:
                    continue  # APFD/APFDc undefined with zero faults in this group
                scores = ae.evaluate_build_scored(build_df)
                scores["build_id"] = build_id
                scores["n_faults"] = build_df["fault_detected"].sum()
                per_build_results.append(scores)

            if per_build_results:
                per_build_df = pd.DataFrame(per_build_results).set_index("build_id")
                summary = per_build_df.drop(columns="n_faults").mean(numeric_only=True)
                results["apfdc_per_build"] = per_build_df
                results["apfdc_summary"] = summary
                results["apfdc_note"] = None
            else:
                results["apfdc_per_build"] = None
                results["apfdc_summary"] = None
                results["apfdc_note"] = (
                    "None of the uploaded builds/batches contained a fault revealing test, "
                    "so APFD/APFDc/TTFF are undefined (they measure how early a fault is found)."
                )
        except Exception as e:
            results["apfdc_per_build"] = None
            results["apfdc_summary"] = None
            results["apfdc_note"] = f"Couldn't compute APFDc for this suite: {e}"

    # ---- 4. SHAP explainability for this suite's test cases ----
    try:
        X_all = il.coerce_feature_columns(df, FEATURE_COLS)[FEATURE_COLS]
        if compute_shap:
            X_sample = X_all.sample(n=shap_sample_n, random_state=42) if len(X_all) > shap_sample_n else X_all

            # Reuse the session-cached explainer if the caller passed one
            # (the dashboard always should); otherwise build one locally.
            # Either way, the SAME explainer instance is used for both the
            # sample below and the single top-priority row further down —
            # building a TreeExplainer walks every tree in the forest, so
            # reusing it (instead of the old bug of building it twice per
            # upload) is what actually fixes the slowdown.
            active_explainer = explainer if explainer is not None else se.build_explainer(rf_model)
            sv, base_value = se.get_shap_values(active_explainer, X_sample)

            top_test = ranked.iloc[0]
            top_row_df = pd.DataFrame([top_test[FEATURE_COLS]]).astype(float)
            sv_top, base_value_top = se.get_shap_values(active_explainer, top_row_df)

            results["shap_beeswarm_fig"] = se.make_beeswarm_fig(sv, X_sample)
            results["shap_bar_fig"] = se.make_bar_fig(sv, X_sample)
            results["shap_waterfall_fig"] = se.make_waterfall_fig(
                sv_top[0], base_value_top, top_row_df.iloc[0].values, FEATURE_COLS
            )
            results["shap_top_test_id"] = top_test.get("test_id", "row 1")
            results["shap_note"] = None
        else:
            results["shap_beeswarm_fig"] = None
            results["shap_bar_fig"] = None
            results["shap_waterfall_fig"] = None
            results["shap_top_test_id"] = None
            results["shap_note"] = (
                "SHAP was skipped for this upload to keep analysis fast. "
                "Open the Explainability tab and click **Generate SHAP for this suite** "
                "to compute it on demand."
            )

    except Exception as e:
        results["shap_beeswarm_fig"] = None
        results["shap_bar_fig"] = None
        results["shap_waterfall_fig"] = None
        results["shap_top_test_id"] = None
        results["shap_note"] = f"Couldn't generate SHAP plots for this suite: {e}"

    return results


def business_impact_summary(analysis: dict) -> dict | None:
    """
    Translate raw APFDc/APFD/TTFF numbers into the plain-English framing
    the proposal promises (earlier fault detection, reduced regression
    cost, practitioner trust) — turning a metrics table into a decision-
    support statement a QA lead or manager can act on without knowing
    what APFDc means. Returns None if there isn't enough labeled data to
    say anything meaningful yet.
    """
    summary = analysis.get("apfdc_summary")
    if summary is None:
        return None

    rf_col = "rf_cost_aware_prioritized"
    baseline_candidates = [c for c in ["random_order", "alphabetical"] if f"apfdc_{c}" in summary.index]
    if not baseline_candidates:
        return None
    baseline = baseline_candidates[0]  # prefer random as the more realistic "no strategy" baseline

    ttff_ai = summary.get(f"ttff_{rf_col}")
    ttff_base = summary.get(f"ttff_{baseline}")
    apfdc_ai = summary.get(f"apfdc_{rf_col}")
    apfdc_base = summary.get(f"apfdc_{baseline}")

    if any(pd.isna(v) for v in [ttff_ai, ttff_base, apfdc_ai, apfdc_base]):
        return None

    time_saved_sec = max(ttff_base - ttff_ai, 0)
    time_saved_pct = (time_saved_sec / ttff_base * 100) if ttff_base > 0 else 0
    apfdc_gain_pct = ((apfdc_ai - apfdc_base) / apfdc_base * 100) if apfdc_base > 0 else 0

    n_faults = None
    if analysis.get("apfdc_per_build") is not None and "n_faults" in analysis["apfdc_per_build"].columns:
        n_faults = int(analysis["apfdc_per_build"]["n_faults"].sum())

    return {
        "baseline_name": "random ordering" if baseline == "random_order" else "alphabetical ordering",
        "time_saved_sec": time_saved_sec,
        "time_saved_pct": time_saved_pct,
        "apfdc_gain_pct": apfdc_gain_pct,
        "ttff_ai": ttff_ai,
        "ttff_base": ttff_base,
        "n_faults": n_faults,
    }


def render_business_impact(analysis: dict, container=st) -> None:
    """Render the 'what this means for your team' callout."""
    impact = business_impact_summary(analysis)
    if impact is None:
        return

    headline = (
        f"⚡ Faults found **{impact['time_saved_pct']:.0f}% faster** "
        f"({impact['time_saved_sec']:.1f}s sooner per build) than {impact['baseline_name']}"
    )
    container.success(headline)

    cols = container.columns(3)
    cols[0].metric(
        "Time to first fault found",
        f"{impact['ttff_ai']:.2f}s",
        delta=f"{impact['time_saved_sec']:.2f}s faster than {impact['baseline_name']}",
        delta_color="inverse",
    )
    cols[1].metric(
        "Fault detection rate (APFDc)",
        f"+{impact['apfdc_gain_pct']:.0f}%",
        help="How much earlier, on average, this ranking surfaces faults across the whole run "
             f"compared to {impact['baseline_name']}. Higher is better.",
    )
    if impact["n_faults"] is not None:
        cols[2].metric("Fault revealing tests in this suite", impact["n_faults"])

    container.caption(
        f"Run this suite in the AI prioritized order and a real bug should turn up about "
        f"{impact['time_saved_pct']:.0f}% sooner than with {impact['baseline_name']}. "
        f"Faster feedback in CI, and less time spent running tests before something actually fails."
    )


def render_plain_english_prioritization(ranked: pd.DataFrame, container=st, label: str = "this suite") -> None:
    """
    'What am I looking at?' box for the Prioritization tab. Cost-aware
    ranking (fault_probability / duration) is the core contribution the
    proposal promises — this translates it out of formula-speak into what
    a QA engineer actually does with it: run the top of the list first.
    """
    if ranked is None or ranked.empty:
        return
    top = ranked.iloc[0]
    top_id = top.get("test_id", "the top test")
    risk_pct = top.get("fault_probability", float("nan")) * 100
    cost = top.get("avg_duration_sec", float("nan"))

    # Use a bordered container, not an expander: this function is called both
    # from top-level tab code and from inside a demo-dataset `st.expander(...)`
    # block, and Streamlit does not allow an expander nested inside another
    # expander. A plain bordered container has no such restriction and works
    # identically in both places.
    box = container.container(border=True)
    box.markdown("**💡 What am I looking at?**")
    box.markdown(
        f"- **This isn't alphabetical or random order, it's a bet on where the bugs are**, "
        f"weighted by how long each test takes to run. Every test gets a "
        f"*\"risk per second\"* score: `predicted fault probability ÷ execution time`. "
        f"A slow test that's somewhat risky can end up ranked below a fast test that's very risky, "
        f"because the fast one gives you the same shot at catching a bug without the wait.\n"
        f"- **For {label}:** run `{top_id}` first, it has a "
        f"**{risk_pct:.0f}% predicted chance** of revealing a fault and only takes "
        f"**{cost:.2f}s**. Best payoff for the time in the whole suite.\n"
        f"- **Why not just go Random or Alphabetical?** Neither one looks at risk or cost, "
        f"they'll happily run 50 safe, slow tests before touching the one that's actually "
        f"going to fail. Check the **APFDc Evaluation** tab to see how much time that costs."
    )


def render_plain_english_model_comparison(comp_df: pd.DataFrame, container=st) -> None:
    """
    Translates accuracy/precision/recall/f1/ROC-AUC into what each one means
    for a QA team's day-to-day risk (missed bugs vs. false alarms), and
    states which model is actually deployed and why.
    """
    if comp_df is None or comp_df.empty:
        return
    try:
        rf_row = comp_df.loc["Random Forest"]
        lr_row = comp_df.loc["Logistic Regression"]
    except KeyError:
        return

    rf_recall, lr_recall = rf_row.get("recall"), lr_row.get("recall")
    rf_prec, lr_prec = rf_row.get("precision"), lr_row.get("precision")

    box = container.container(border=True)
    box.markdown("**💡 What do these numbers mean?**")
    box.markdown(
        "- **Recall** is the one to care about most: of the tests that "
        "*actually* revealed a fault, how many did the model correctly flag as "
        "high risk? Low recall means real bugs slip through unranked.\n"
        "- **Precision** is the flip side: of the tests the model flagged as risky, "
        "how many really were? Low precision means noisy \"cry wolf\" flags that "
        "waste attention.\n"
        "- **ROC AUC** rolls both into one number for ranking quality regardless of "
        "threshold. It's the one that matters most for *prioritization* specifically, "
        "since this is about ordering, not a single flag/no flag cutoff.\n"
    )
    if pd.notna(rf_recall) and pd.notna(lr_recall):
        better = "Random Forest" if rf_recall >= lr_recall else "Logistic Regression"
        box.markdown(
            f"- **On this data, {better} catches a bigger share of real faults** "
            f"(recall {rf_recall:.0%} vs {lr_recall:.0%} for RF vs LR). Random Forest is the "
            f"model actually used for prioritization. Logistic Regression stays alongside it "
            f"as a simple baseline, so you can check the RF's edge is real and not just noise "
            f"from a more complex model."
        )


def render_plain_english_overview(full_df, n_company_rows, container=st) -> None:
    """Frames the raw record counts on the Overview tab as 'why this matters'."""
    box = container.container(border=True)
    box.markdown("**💡 What does this mean for the model?**")
    box.markdown(
        f"- The model was trained on **{len(full_df):,} historical test "
        f"executions**. That's what it knows about which signals (complexity, coverage, "
        f"fail history, etc.) tend to predict a fault.\n"
        f"- Every company suite you **save** (not just analyze) adds real, labeled outcomes "
        f"to that knowledge, **{n_company_rows:,} rows** contributed so far. "
        f"More real world labeled data generally means predictions that fit *your* codebase's "
        f"actual failure patterns better, not just the synthetic training data.\n"
        f"- Retraining only kicks in once enough new labeled data has come in (see the Upload "
        f"tab), and a retrained model only goes live if it's not worse than the one currently "
        f"running. So contributing data can only help, it won't quietly break what's in production."
    )


_SHAP_PLAIN_ENGLISH = {
    "beeswarm": (
        "**Read this as:** every dot is one test run. Dots to the right pushed that test's "
        "risk score *up*, dots to the left pushed it *down*. Color shows whether that feature's "
        "own value was high or low for that dot. Features are stacked with the most influential "
        "at the top, so the top row is the biggest reason the model ranks tests the way it does "
        "across the whole suite."
    ),
    "bar": (
        "**Read this as:** a leaderboard of which signals matter most, on average, across every "
        "test in the suite. Longer bar means the model leans on that signal more heavily when "
        "deciding fault risk. Handy for explaining to a manager or reviewer why the model "
        "prioritizes the way it does, without needing to get into SHAP math."
    ),
    "waterfall": (
        "**Read this as:** a receipt for one specific test's ranking. Start from the model's "
        "average prediction across all tests, then each bar shows one feature pushing *this* "
        "test's score up (orange) or down (teal) until you reach its final predicted risk. "
        "This answers \"why is this test at the top of my list?\", useful when a QA lead "
        "wants to actually trust the ranking, not just take it on faith."
    ),
}


def render_plain_english_shap(kind: str, container=st) -> None:
    text = _SHAP_PLAIN_ENGLISH.get(kind)
    if text:
        container.info(text)


st.title("AI Driven Test Case Prioritization Dashboard")
st.caption("Upload a company's test suite to get cost aware prioritization, model comparison, "
           "APFDc evaluation, and SHAP explainability — computed on that suite specifically.")

rf_model, lr_model = load_models()
full_df, test_df, comparison_df, importances_df = load_data()
shared_explainer = get_shap_explainer(rf_model)

PAGE_LABELS = ["📤 Upload Company Suite", "Overview", "Prioritization",
               "Model Comparison", "APFDc Evaluation", "Explainability"]

with st.sidebar:
    st.markdown("## Navigation")
    page = st.radio("Go to", PAGE_LABELS, label_visibility="collapsed")

# =========================================================================
# TAB: UPLOAD COMPANY SUITE (landing page — drives every tab below)
# =========================================================================
if page == "📤 Upload Company Suite":
    st.subheader("Upload a Company Test Suite")
    st.caption(
        "Upload any CSV of test case data — column names don't need to match ours. "
        "Once you confirm the mapping and analyze it, the Overview, Prioritization, "
        "Model Comparison, APFDc Evaluation, and Explainability tabs will all show "
        "results computed on **this suite**."
    )

    uploaded_file = st.file_uploader("Upload test suite (CSV)", type=["csv"])

    if uploaded_file is not None:
        raw_df = None
        read_errors = []
        # Try progressively more forgiving parses so a suite of "any
        # complexity" — semicolon-delimited exports, non-UTF-8 encodings
        # from older tools, stray BOM markers — still loads instead of
        # bouncing the user with a raw parser traceback.
        attempts = [
            dict(),
            dict(encoding="utf-8-sig"),
            dict(encoding="latin-1"),
            dict(sep=None, engine="python"),                    # auto-detect delimiter
            dict(sep=None, engine="python", encoding="latin-1"),
        ]
        for kwargs in attempts:
            try:
                uploaded_file.seek(0)
                candidate = pd.read_csv(uploaded_file, **kwargs)
                if candidate.shape[1] >= 1:
                    raw_df = candidate
                    break
            except Exception as e:
                read_errors.append(str(e))

        if raw_df is None:
            st.error(
                "Couldn't read this file as CSV even after trying alternate "
                f"encodings/delimiters. Last error: {read_errors[-1] if read_errors else 'unknown'}"
            )
        elif raw_df.shape[1] == 1:
            st.warning(
                "This file parsed as a single column — double check it's actually "
                "comma/semicolon/tab delimited and not, e.g., a text export."
            )

        if raw_df is not None:
            st.markdown(f"**{len(raw_df)} rows, {len(raw_df.columns)} columns detected.**")
            st.dataframe(raw_df.head(5), use_container_width=True)


            st.markdown("#### Confirm column mapping")
            st.caption("Auto suggested where possible — please check every field, especially any left blank. "
                       "Test ID / Build ID are optional; we'll generate them if not provided.")

            suggested = il.suggest_column_mapping(list(raw_df.columns))
            column_options = ["(none)"] + list(raw_df.columns)

            user_mapping = {}
            cols_ui = st.columns(2)
            all_fields = il.ID_COLS + il.FEATURE_COLS + [il.TARGET_COL]
            for i, field in enumerate(all_fields):
                default = suggested.get(field)
                default_idx = column_options.index(default) if default in column_options else 0
                with cols_ui[i % 2]:
                    optional_fields = il.ID_COLS + [il.TARGET_COL]
                    label = field + (" (optional)" if field in optional_fields else "")
                    choice = st.selectbox(label, column_options, index=default_idx, key=f"map_{field}")
                user_mapping[field] = None if choice == "(none)" else choice

            if st.button("Analyze this suite", type="primary"):
                conflicts = il.find_mapping_conflicts(user_mapping)
                mapped_df, missing = il.apply_mapping(raw_df, user_mapping)

                if conflicts:
                    conflict_msgs = [
                        f"**{raw}** is mapped to both {', '.join(fields)}"
                        for raw, fields in conflicts.items()
                    ]
                    st.error(
                        "The same uploaded column is mapped to more than one field — "
                        "fix this before analyzing, since it would silently corrupt the "
                        "features:\n\n" + "\n".join(f"- {m}" for m in conflict_msgs)
                    )
                elif missing:
                    st.error(
                        f"Missing required feature(s): {', '.join(missing)}. "
                        f"Please map every required field above before continuing."
                    )
                else:
                    with st.spinner("Running prioritization, model comparison, and APFDc..."):
                        # SHAP is computed on demand from the Explainability tab
                        # (see "Generate SHAP for this suite" button there), not
                        # here, so the upload itself stays fast regardless of
                        # suite size.
                        analysis = analyze_suite(
                            mapped_df, rf_model, lr_model,
                            compute_shap=False, explainer=shared_explainer,
                        )

                    st.session_state["suite_analysis"] = analysis
                    st.session_state["suite_mapped_df"] = il.ensure_ids(mapped_df)
                    st.session_state["suite_filename"] = uploaded_file.name
                    st.success(
                        f"Analyzed {analysis['n_rows']} rows from **{uploaded_file.name}**. "
                        f"Check the Overview, Prioritization, Model Comparison, APFDc Evaluation, "
                        f"and Explainability tabs to see the results."
                    )
                    render_business_impact(analysis)

    if "suite_analysis" in st.session_state:
        st.markdown("---")
        st.markdown(f"#### Currently loaded suite: `{st.session_state['suite_filename']}`")
        analysis = st.session_state["suite_analysis"]
        has_labels = analysis["has_labels"]

        if has_labels:
            st.success("This suite includes labels and can be added to the training pool.")
        else:
            st.info(
                "No usable result/outcome column detected — this suite was ranked only. "
                "It won't be used for retraining since there's no ground truth to learn from."
            )

        if st.button("Save this suite to my dataset & check for retraining"):
            mapped_df = st.session_state["suite_mapped_df"]
            il.log_upload(mapped_df, st.session_state["suite_filename"], has_labels)
            n_added = il.append_to_training_pool(mapped_df)
            st.write(f"Added {n_added} labeled rows to the persistent training pool "
                     f"(see the Overview tab).")

            status = il.maybe_retrain()
            if status["retrained"]:
                if status["accepted"]:
                    st.success(status["message"])
                    st.cache_resource.clear()  # force dashboard to reload the new active model
                    st.info("Model reloaded — every tab now uses the updated model.")
                else:
                    st.warning(status["message"])
            else:
                st.info(status["message"])

    st.markdown("---")
    st.markdown("#### Training pool & retrain status")
    if os.path.exists(il.TRAINING_POOL_PATH):
        pool_df = pd.read_csv(il.TRAINING_POOL_PATH)
        st.write(f"Persistent training pool: **{len(pool_df)} labeled rows** collected from uploads so far.")
    else:
        st.write("No uploaded labeled data yet — training pool is empty.")

    new_rows = il.rows_since_last_retrain()
    st.write(f"New labeled rows since last retrain: **{new_rows}** "
             f"(retrains automatically once this reaches {il.MIN_NEW_LABELED_ROWS}).")

    if os.path.exists(il.UPLOADS_LOG_PATH):
        st.markdown("#### Upload history")
        st.dataframe(pd.read_csv(il.UPLOADS_LOG_PATH), use_container_width=True)

# =========================================================================
# TAB: OVERVIEW
# =========================================================================
if page == "Overview":
    st.subheader("Dataset Overview")

    pool_df = pd.read_csv(il.TRAINING_POOL_PATH) if os.path.exists(il.TRAINING_POOL_PATH) else pd.DataFrame()
    n_company_rows = len(pool_df)
    n_company_faults = int(pool_df[TARGET_COL].sum()) if n_company_rows else 0

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Original dataset records", f"{len(full_df):,}")
    col2.metric("Company contributed records (saved)", f"{n_company_rows:,}")
    col3.metric("Total records used for training", f"{len(full_df) + n_company_rows:,}")
    combined_fault_rate = (full_df[TARGET_COL].sum() + n_company_faults) / (len(full_df) + n_company_rows) \
        if (len(full_df) + n_company_rows) > 0 else 0
    col4.metric("Combined fault detection rate", f"{combined_fault_rate:.1%}")

    render_plain_english_overview(full_df, n_company_rows)

    if "suite_analysis" in st.session_state and not st.session_state["suite_analysis"]["has_labels"]:
        st.caption(
            f"Note: the currently loaded suite (`{st.session_state['suite_filename']}`) has no labels, "
            f"so it's ranked but not counted here — only saved, labeled suites contribute to training."
        )
    elif "suite_analysis" in st.session_state:
        st.caption(
            f"Note: `{st.session_state['suite_filename']}` is analyzed but only added to the counts above "
            f"once you click **Save this suite to my dataset** on the Upload tab."
        )

    st.markdown("#### Fault detection rate per build (original dataset)")
    fault_by_build = full_df.groupby("build_id")[TARGET_COL].mean()
    st.line_chart(fault_by_build)

    if "company_name" in full_df.columns:
        st.markdown("#### Industrial context (dashboard filtering only — not model inputs)")
        mcol1, mcol2, mcol3 = st.columns(3)
        mcol1.metric("Companies", full_df["company_name"].nunique())
        mcol2.metric("Projects", full_df["project_name"].nunique())
        mcol3.metric("Modules", full_df["module"].nunique())

    st.markdown("#### Sample of original dataset")
    st.dataframe(full_df.head(20), use_container_width=True)

    if n_company_rows > 0:
        st.markdown("#### Sample of company contributed data (saved)")
        st.dataframe(pool_df.head(20), use_container_width=True)

# =========================================================================
# TAB: PRIORITIZATION
# =========================================================================
if page == "Prioritization":
    if "suite_analysis" in st.session_state:
        analysis = st.session_state["suite_analysis"]
        st.subheader(f"Prioritized Execution Order — {st.session_state['suite_filename']}")
        ranked = analysis["ranked_df"]
        display_cols = [c for c in ["test_id", "fault_probability", "avg_duration_sec",
                                     "cost_aware_score", TARGET_COL] if c in ranked.columns]
        st.markdown("**AI prioritized order for this suite** (highest predicted fault risk per unit cost first)")
        st.dataframe(ranked[display_cols].round(4), use_container_width=True)

        st.download_button(
            "⬇️ Download prioritized run order (CSV)",
            data=ranked[display_cols].to_csv(index=True),
            file_name=f"prioritized_order_{st.session_state['suite_filename'].rsplit('.', 1)[0]}.csv",
            mime="text/csv",
            help="Rank ordered test_id list, ready to feed directly into a CI pipeline's execution order.",
        )

        render_plain_english_prioritization(ranked, label=f"`{st.session_state['suite_filename']}`")

        if analysis["has_labels"]:
            n_faults = ranked[TARGET_COL].sum()
            st.info(f"This suite actually contained {int(n_faults)} fault revealing test executions.")
        st.markdown("---")
        st.caption("Below: the built in demo dataset, for reference/comparison.")

    with st.expander("Demo dataset: Model Driven Test Prioritization", expanded=("suite_analysis" not in st.session_state)):
        has_meta = "company_name" in test_df.columns

        scoped_df = test_df
        if has_meta:
            st.caption("Scope the demo suite to a specific company / project / module — "
                       "this only filters the view, it never changes how the model scores tests.")
            fcol1, fcol2, fcol3 = st.columns(3)
            with fcol1:
                company_choice = st.selectbox(
                    "Company", ["All companies"] + sorted(test_df["company_name"].dropna().unique()))
            scoped_df = test_df if company_choice == "All companies" else test_df[test_df["company_name"] == company_choice]

            with fcol2:
                project_options = sorted(scoped_df["project_name"].dropna().unique())
                project_choice = st.selectbox("Project", ["All projects"] + project_options)
            if project_choice != "All projects":
                scoped_df = scoped_df[scoped_df["project_name"] == project_choice]

            with fcol3:
                module_options = sorted(scoped_df["module"].dropna().unique())
                module_choice = st.selectbox("Module", ["All modules"] + module_options)
            if module_choice != "All modules":
                scoped_df = scoped_df[scoped_df["module"] == module_choice]

        build_options = sorted(scoped_df["build_id"].unique())
        if len(build_options) == 0:
            st.warning("No test cases match that company/project/module combination in this build split.")
            st.stop()
        selected_build = st.selectbox("Select a CI build to prioritize", build_options)

        build_df = scoped_df[scoped_df["build_id"] == selected_build].copy()
        X = build_df[FEATURE_COLS]
        build_df["fault_probability"] = rf_model.predict_proba(X)[:, 1]
        build_df["cost_aware_score"] = build_df["fault_probability"] / build_df["avg_duration_sec"]

        prioritized = build_df.sort_values("cost_aware_score", ascending=False).reset_index(drop=True)
        prioritized.index = prioritized.index + 1
        prioritized.index.name = "Priority Rank"

        display_cols = (["company_name", "project_name", "module"] if has_meta else []) + \
            ["test_id", "fault_probability", "avg_duration_sec", "cost_aware_score", "fault_detected"]

        st.markdown(f"**AI prioritized execution order for build {selected_build}** "
                    f"(highest predicted fault risk per unit cost first)")
        st.dataframe(
            prioritized[display_cols].round(4),
            use_container_width=True,
        )

        st.download_button(
            "⬇️ Download prioritized run order (CSV)",
            data=prioritized[display_cols].to_csv(index=True),
            file_name=f"prioritized_order_build_{selected_build}.csv",
            mime="text/csv",
            help="Rank ordered test_id list, ready to feed directly into a CI pipeline's execution order.",
        )

        n_faults = build_df["fault_detected"].sum()
        st.info(f"This build actually contained {n_faults} fault revealing test executions.")

        render_plain_english_prioritization(prioritized, label=f"build {selected_build}")

        st.markdown("#### Compare against baseline orderings")
        st.caption("Random and Alphabetical are the standard baselines TCP research compares against.")

        alphabetical = build_df.sort_values("test_id").reset_index(drop=True)
        random_ord = build_df.sample(frac=1, random_state=1).reset_index(drop=True)

        def first_fault_rank(df):
            idx = df.index[df["fault_detected"] == 1]
            return int(idx[0]) + 1 if len(idx) > 0 else "no fault in this build"

        comparison = pd.DataFrame({
            "Ordering": ["Alphabetical", "Random", "AI Prioritized (cost aware)"],
            "Rank of first fault found": [
                first_fault_rank(alphabetical),
                first_fault_rank(random_ord),
                first_fault_rank(prioritized.reset_index(drop=True)),
            ],
        })
        st.dataframe(comparison, use_container_width=True, hide_index=True)
        st.caption("Lower rank = the first real fault was found sooner in the execution order. "
                   "See the 'APFDc Evaluation' tab for aggregated APFD/APFDc/TTFF scores across all builds.")

# =========================================================================
# TAB: MODEL COMPARISON
# =========================================================================
if page == "Model Comparison":
    if "suite_analysis" in st.session_state:
        analysis = st.session_state["suite_analysis"]
        st.subheader(f"Random Forest vs Logistic Regression — {st.session_state['suite_filename']}")

        if analysis["model_comparison_df"] is not None:
            st.dataframe(analysis["model_comparison_df"].round(4), use_container_width=True)
            if analysis["model_comparison_note"]:
                st.caption(analysis["model_comparison_note"])

            fig, ax = plt.subplots()
            analysis["model_comparison_df"][["accuracy", "precision", "recall", "f1", "roc_auc"]].T.plot(
                kind="bar", ax=ax
            )
            ax.set_ylabel("Score")
            ax.set_title(f"Model Comparison — {st.session_state['suite_filename']}")
            ax.legend(title="Model")
            st.pyplot(fig)

            render_plain_english_model_comparison(analysis["model_comparison_df"])
        else:
            st.warning(analysis["model_comparison_note"])

        st.markdown("---")
        st.caption("Below: model comparison on the built in held out demo test set, for reference.")

    with st.expander("Demo dataset: Random Forest vs Logistic Regression", expanded=("suite_analysis" not in st.session_state)):
        st.dataframe(comparison_df.round(4), use_container_width=True)

        fig, ax = plt.subplots()
        comparison_df[["accuracy", "precision", "recall", "f1", "roc_auc"]].T.plot(kind="bar", ax=ax)
        ax.set_ylabel("Score")
        ax.set_title("Model Comparison Metrics (demo dataset)")
        ax.legend(title="Model")
        st.pyplot(fig)

        render_plain_english_model_comparison(comparison_df)

        st.markdown("#### Random Forest Feature Importances")
        st.bar_chart(importances_df)

# =========================================================================
# TAB: APFDc EVALUATION
# =========================================================================
if page == "APFDc Evaluation":
    st.caption(
        "APFD (uniform cost) and APFDc (cost aware) measure how early faults are "
        "detected; higher is better. TTFF (Time to First Failure) measures cumulative "
        "execution cost consumed before the first fault is found; lower is better."
    )

    if "suite_analysis" in st.session_state:
        analysis = st.session_state["suite_analysis"]
        st.subheader(f"Prioritization Effectiveness — {st.session_state['suite_filename']}")

        render_business_impact(analysis)

        if analysis["apfdc_summary"] is not None:
            summary = analysis["apfdc_summary"]
            orderings = ["alphabetical", "random_order", "rf_prioritized",
                         "rf_cost_aware_prioritized", "lr_prioritized"]
            display_names = {
                "alphabetical": "Alphabetical",
                "random_order": "Random",
                "rf_prioritized": "RF (risk only)",
                "rf_cost_aware_prioritized": "RF (cost aware)",
                "lr_prioritized": "Logistic Regression",
            }
            metrics_table = pd.DataFrame({
                "Ordering": [display_names[o] for o in orderings],
                "APFD": [summary.get(f"apfd_{o}", float("nan")) for o in orderings],
                "APFDc": [summary.get(f"apfdc_{o}", float("nan")) for o in orderings],
                "TTFF (sec)": [summary.get(f"ttff_{o}", float("nan")) for o in orderings],
            }).set_index("Ordering")

            st.markdown("#### Mean scores for this suite")
            st.dataframe(metrics_table.round(4), use_container_width=True)

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("##### APFD / APFDc by ordering")
                st.bar_chart(metrics_table[["APFD", "APFDc"]])
            with col2:
                st.markdown("##### TTFF by ordering (lower = better)")
                st.bar_chart(metrics_table[["TTFF (sec)"]])

            best_apfdc = metrics_table["APFDc"].idxmax()
            st.info(f"Best APFDc for this suite: **{best_apfdc}** ({metrics_table.loc[best_apfdc, 'APFDc']:.4f}).")

            if analysis["apfdc_per_build"] is not None:
                st.markdown("#### Per build/batch breakdown")
                st.dataframe(analysis["apfdc_per_build"].round(4), use_container_width=True)
        else:
            st.warning(analysis["apfdc_note"])

        st.markdown("---")
        st.caption("Below: APFDc results on the built in demo dataset, for reference.")

    with st.expander("Demo dataset: APFD / APFDc / TTFF", expanded=("suite_analysis" not in st.session_state)):
        apfdc_path = f"{OUTPUT_DIR}/apfdc_summary.csv"
        per_build_path = f"{OUTPUT_DIR}/apfdc_results_per_build.csv"

        if os.path.exists(apfdc_path):
            summary = pd.read_csv(apfdc_path, index_col=0).squeeze("columns")

            orderings = ["alphabetical", "random_order", "rf_prioritized",
                         "rf_cost_aware_prioritized", "lr_prioritized"]
            display_names = {
                "alphabetical": "Alphabetical",
                "random_order": "Random",
                "rf_prioritized": "RF (risk only)",
                "rf_cost_aware_prioritized": "RF (cost aware)",
                "lr_prioritized": "Logistic Regression",
            }

            metrics_table = pd.DataFrame({
                "Ordering": [display_names[o] for o in orderings],
                "APFD": [summary.get(f"apfd_{o}", float("nan")) for o in orderings],
                "APFDc": [summary.get(f"apfdc_{o}", float("nan")) for o in orderings],
                "TTFF (sec)": [summary.get(f"ttff_{o}", float("nan")) for o in orderings],
            }).set_index("Ordering")

            st.markdown("#### Mean scores across all demo test builds")
            st.dataframe(metrics_table.round(4), use_container_width=True)

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("##### APFD / APFDc by ordering")
                st.bar_chart(metrics_table[["APFD", "APFDc"]])
            with col2:
                st.markdown("##### TTFF by ordering (lower = better)")
                st.bar_chart(metrics_table[["TTFF (sec)"]])

            best_apfdc = metrics_table["APFDc"].idxmax()
            best_ttff = metrics_table["TTFF (sec)"].idxmin()
            st.info(
                f"Best APFDc: **{best_apfdc}** ({metrics_table.loc[best_apfdc, 'APFDc']:.4f}). "
                f"Fastest to first fault: **{best_ttff}** "
                f"({metrics_table.loc[best_ttff, 'TTFF (sec)']:.2f} sec)."
            )

            if os.path.exists(per_build_path):
                st.markdown("#### Per build breakdown")
                per_build = pd.read_csv(per_build_path, index_col=0)
                st.dataframe(per_build.round(4), use_container_width=True)
                render_business_impact({"apfdc_summary": summary, "apfdc_per_build": per_build})
            else:
                render_business_impact({"apfdc_summary": summary, "apfdc_per_build": None})
        else:
            st.warning("Run `src/apfdc_eval.py` first to generate these results.")

# =========================================================================
# TAB: EXPLAINABILITY
# =========================================================================
if page == "Explainability":
    if "suite_analysis" in st.session_state:
        analysis = st.session_state["suite_analysis"]
        st.subheader(f"SHAP Explainability — {st.session_state['suite_filename']}")

        if analysis.get("shap_beeswarm_fig") is not None:
            st.markdown("#### Global Feature Importance (Beeswarm) — this suite")
            st.pyplot(analysis["shap_beeswarm_fig"])
            render_plain_english_shap("beeswarm")

            st.markdown("#### Global Mean |SHAP Value| Ranking — this suite")
            st.pyplot(analysis["shap_bar_fig"])
            render_plain_english_shap("bar")

            st.markdown(f"#### Local Explanation — highest priority test case "
                        f"(`{analysis['shap_top_test_id']}`)")
            st.pyplot(analysis["shap_waterfall_fig"])
            render_plain_english_shap("waterfall")
        else:
            st.info(analysis["shap_note"])
            n_rows = st.session_state["suite_mapped_df"].shape[0]
            sample_n = min(150, n_rows)
            if st.button(f"🔍 Generate SHAP for this suite (~{sample_n} rows)", type="primary"):
                with st.spinner("Computing SHAP values for this suite..."):
                    shap_results = analyze_suite(
                        st.session_state["suite_mapped_df"], rf_model, lr_model,
                        compute_shap=True, shap_sample_n=sample_n, explainer=shared_explainer,
                    )
                # merge just the SHAP-related keys back into the stored analysis
                for key in ("shap_beeswarm_fig", "shap_bar_fig", "shap_waterfall_fig",
                            "shap_top_test_id", "shap_note"):
                    st.session_state["suite_analysis"][key] = shap_results[key]
                st.rerun()

        st.markdown("---")
        st.caption("Below: SHAP explainability on the built in demo dataset, for reference.")

    with st.expander("Demo dataset: SHAP Explainability", expanded=("suite_analysis" not in st.session_state)):
        st.caption("Generated by running src/shap_explain.py (requires the shap package)")

        images = {
            "Global Feature Importance (Beeswarm)": ("shap_summary_beeswarm.png", "beeswarm"),
            "Global Mean |SHAP Value| Ranking": ("shap_importance_bar.png", "bar"),
            "Local Explanation (Single Test Case)": ("shap_local_example.png", "waterfall"),
        }

        any_found = False
        for title, (filename, kind) in images.items():
            path = f"{OUTPUT_DIR}/{filename}"
            if os.path.exists(path):
                any_found = True
                st.markdown(f"#### {title}")
                st.image(path, width=800)
                render_plain_english_shap(kind)


        if not any_found:
            st.warning(
                "No SHAP plots found. Run `pip install shap` then "
                "`python3 src/shap_explain.py` to generate them, then refresh this page."
            )
