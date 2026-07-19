"""
shap_explain.py
----------------
Generates SHAP explainability outputs for the Random Forest model:
  - Global feature importance (summary/beeswarm plot)
  - Global mean |SHAP value| bar plot
  - Local explanation for a single test case (waterfall plot)

Run this on your own machine (requires the `shap` package):
    pip install shap
    python3 src/shap_explain.py

NOTE: This was written and reviewed but NOT executed in the build
environment, because `shap` could not be installed there (no network
access). Run it locally and check the printed output / saved plots
before using them in your report. If you hit any error, paste it back
to me and I'll fix it directly.
"""

import os
import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt

import incremental_learning as il

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
MODEL_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

FEATURE_COLS = [
    "complexity",
    "avg_duration_sec",
    "coverage_pct",
    "exec_count_so_far",
    "hist_fail_rate",
    "builds_since_last_fail",
    "consecutive_passes",
]


def build_explainer(model):
    """
    Build a shap.TreeExplainer once. Building this walks every tree in the
    forest, which is the expensive part of SHAP — reuse the same explainer
    across every call instead of constructing a new one per computation.
    Callers that need SHAP values for both a sample and a single row should
    build ONE explainer and pass it to get_shap_values twice, rather than
    calling get_shap_values(model, X) which used to rebuild it each time.
    """
    return shap.TreeExplainer(model)


def get_shap_values(explainer_or_model, X):
    """
    Compute SHAP values for the positive (fault-detected) class, handling
    the different shapes/formats different shap versions return for
    sklearn RandomForestClassifier:
      - list [class0_array, class1_array]                       (older shap)
      - single array shaped (n_samples, n_features, n_classes)   (newer shap)
      - single array shaped (n_samples, n_features)               (already single-output)
    Returns (sv_positive_class, base_value) where sv_positive_class is a
    2D (n_samples, n_features) array and base_value is a scalar.

    Accepts either a fitted model (builds a fresh explainer — convenient
    for one-off scripts) or an already-built explainer from build_explainer
    (fast path — reuse this in the dashboard so the tree structures aren't
    rebuilt on every call).
    """
    if isinstance(explainer_or_model, shap.TreeExplainer):
        explainer = explainer_or_model
    else:
        explainer = shap.TreeExplainer(explainer_or_model)

    shap_values = explainer.shap_values(X)

    if isinstance(shap_values, list):
        sv_positive_class = shap_values[1]
    elif shap_values.ndim == 3:
        sv_positive_class = shap_values[:, :, 1]
    else:
        sv_positive_class = shap_values

    base_value = explainer.expected_value
    if hasattr(base_value, "__len__"):
        base_value = base_value[1] if len(base_value) > 1 else base_value[0]

    return sv_positive_class, base_value


import numpy as np
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrow

# ---------------------------------------------------------------------------
# Visual identity for every SHAP plot in this project.
#
# Rather than call shap.summary_plot()/shap.plots.waterfall() directly (their
# defaults are what made the original plots look like generic library
# output — tiny figure size, no titles, stock red/blue), these functions
# pull the raw SHAP arrays out of the shap library and draw them by hand
# with matplotlib, matching one consistent style: a slate/indigo palette,
# descriptive titles, subtitles that state what the reader is looking at,
# and print-quality sizing (readable at both dashboard and A4-report scale).
# ---------------------------------------------------------------------------

_INK = "#1F2430"          # near-black text
_SUBTLE = "#6B7280"       # secondary text / gridlines
_RISK_HIGH = "#C2410C"    # burnt orange — "raises risk"
_RISK_LOW = "#0E7490"     # teal — "lowers risk"
_BAR_FILL = "#334155"     # slate — neutral magnitude bars
_BG = "#FFFFFF"

_CMAP = LinearSegmentedColormap.from_list("risk_cmap", [_RISK_LOW, "#D9D9D9", _RISK_HIGH])

_DISPLAY_NAMES = {
    "complexity": "Code Complexity",
    "avg_duration_sec": "Avg. Execution Time (s)",
    "coverage_pct": "Statement Coverage (%)",
    "exec_count_so_far": "Executions So Far",
    "hist_fail_rate": "Historical Fail Rate",
    "builds_since_last_fail": "Builds Since Last Fail",
    "consecutive_passes": "Consecutive Passes",
}


def _display_name(col: str) -> str:
    return _DISPLAY_NAMES.get(col, col.replace("_", " ").title())


def _apply_base_style(ax, fig):
    fig.patch.set_facecolor(_BG)
    ax.set_facecolor(_BG)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(_SUBTLE)
    ax.tick_params(colors=_INK, labelsize=11)
    ax.xaxis.label.set_color(_INK)
    ax.yaxis.label.set_color(_INK)


def make_beeswarm_fig(sv_positive_class, X):
    """
    Global feature-effect plot: one dot per test-execution record per
    feature, jittered vertically, colored by that feature's own value.
    Rows are ordered by mean |SHAP value| (most influential feature on top),
    matching the standard SHAP beeswarm reading convention.
    """
    feature_names = list(X.columns)
    sv = np.asarray(sv_positive_class)
    X_vals = X.to_numpy(dtype=float)

    order = np.argsort(-np.abs(sv).mean(axis=0))
    n_features = len(feature_names)

    fig, ax = plt.subplots(figsize=(10, 1.05 * n_features + 2), dpi=150)
    _apply_base_style(ax, fig)

    rng = np.random.default_rng(0)
    for row_pos, feat_idx in enumerate(order):
        y = n_features - 1 - row_pos
        feat_vals = X_vals[:, feat_idx]
        vmin, vmax = np.percentile(feat_vals, [2, 98])
        if vmax > vmin:
            norm_vals = np.clip((feat_vals - vmin) / (vmax - vmin), 0, 1)
        else:
            norm_vals = np.full_like(feat_vals, 0.5)

        jitter = rng.uniform(-0.32, 0.32, size=len(feat_vals))
        ax.scatter(
            sv[:, feat_idx], y + jitter,
            c=norm_vals, cmap=_CMAP, vmin=0, vmax=1,
            s=22, alpha=0.75, linewidths=0, zorder=3,
        )

    ax.axvline(0, color=_SUBTLE, linewidth=1, zorder=1)
    ax.set_yticks(range(n_features))
    ax.set_yticklabels([_display_name(feature_names[i]) for i in reversed(order)], fontsize=12)
    ax.set_xlabel("SHAP value  (impact on predicted failure risk)", fontsize=11.5, labelpad=10)
    ax.set_ylim(-0.8, n_features - 0.2)
    ax.grid(axis="x", color="#EEF0F3", zorder=0)

    sm = mpl.cm.ScalarMappable(cmap=_CMAP, norm=mpl.colors.Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["Low", "High"])
    cbar.set_label("Feature value", fontsize=10.5, color=_INK)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(colors=_INK)

    fig.suptitle("Which signals drive the model's fault-risk predictions?",
                 fontsize=15, fontweight="bold", color=_INK, x=0.02, ha="left", y=1.0)
    ax.set_title(
        "Each dot is one test execution. Right of center = pushed risk up; "
        "left = pushed risk down. Color = that feature's own value.",
        fontsize=10.5, color=_SUBTLE, loc="left", pad=14,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return fig


def make_bar_fig(sv_positive_class, X):
    """Global mean |SHAP value| ranking — which features matter most overall."""
    feature_names = list(X.columns)
    sv = np.asarray(sv_positive_class)
    mean_abs = np.abs(sv).mean(axis=0)
    order = np.argsort(mean_abs)  # ascending, so largest ends up at top of barh

    labels = [_display_name(feature_names[i]) for i in order]
    values = mean_abs[order]

    fig, ax = plt.subplots(figsize=(9, 0.6 * len(feature_names) + 2), dpi=150)
    _apply_base_style(ax, fig)

    bars = ax.barh(labels, values, color=_BAR_FILL, height=0.6, zorder=3)
    bars[-1].set_color(_RISK_HIGH)  # highlight the single most influential feature

    for bar, val in zip(bars, values):
        ax.text(val + max(values) * 0.015, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=10.5, color=_INK)

    ax.set_xlabel("Mean |SHAP value|  (average influence on model output)", fontsize=11.5, labelpad=10)
    ax.grid(axis="x", color="#EEF0F3", zorder=0)
    ax.set_xlim(0, max(values) * 1.18)

    fig.suptitle("Overall feature importance for fault-risk prediction",
                 fontsize=15, fontweight="bold", color=_INK, x=0.02, ha="left", y=1.02)
    ax.set_title(
        f"'{labels[-1]}' is the single strongest driver of predicted risk across all test cases.",
        fontsize=10.5, color=_SUBTLE, loc="left", pad=14,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    return fig


def make_waterfall_fig(sv_row, base_value, x_row, feature_names):
    """
    Local explanation for a single test case: starts at the model's average
    prediction and shows how each feature's value pushes this specific
    test's risk score up or down until it reaches the final prediction.
    """
    sv_row = np.asarray(sv_row, dtype=float)
    order = np.argsort(-np.abs(sv_row))  # largest absolute effect first

    labels = [f"{_display_name(feature_names[i])} = {x_row[i]:g}" for i in order]
    values = sv_row[order]

    final_value = base_value + values.sum()
    n = len(values)

    fig, ax = plt.subplots(figsize=(10.5, 0.62 * n + 2.4), dpi=150)
    _apply_base_style(ax, fig)

    cumulative = base_value
    y_positions = list(range(n, 0, -1))
    bar_height = 0.55

    for y, val, label in zip(y_positions, values, labels):
        color = _RISK_HIGH if val >= 0 else _RISK_LOW
        left = cumulative if val >= 0 else cumulative + val
        width = abs(val)
        ax.barh(y, width, left=left, height=bar_height, color=color, zorder=3,
                edgecolor="white", linewidth=0.5)
        text_x = cumulative + val / 2
        ax.text(text_x, y, f"{val:+.3f}", ha="center", va="center",
                fontsize=9.5, color="white", fontweight="bold", zorder=4)
        cumulative += val

    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels, fontsize=11)
    ax.axvline(base_value, color=_SUBTLE, linestyle="--", linewidth=1, zorder=1)
    ax.axvline(final_value, color=_INK, linestyle="-", linewidth=1.3, zorder=1)

    ax.text(base_value, n + 0.85, f"Average risk\nE[f(x)] = {base_value:.3f}",
            ha="center", fontsize=9.5, color=_SUBTLE)
    ax.text(final_value, 0.05, f"This test's predicted risk\nf(x) = {final_value:.3f}",
            ha="center", va="top", fontsize=9.5, color=_INK, fontweight="bold")

    ax.set_ylim(-0.3, n + 1.3)
    ax.set_xlabel("Predicted fault-detection probability", fontsize=11.5, labelpad=10)
    ax.grid(axis="x", color="#EEF0F3", zorder=0)

    fig.suptitle("Why did the model rank this test case this way?",
                 fontsize=15, fontweight="bold", color=_INK, x=0.02, ha="left", y=1.0)
    ax.set_title(
        "Orange bars raise this test's predicted risk; teal bars lower it, "
        "starting from the model's average prediction.",
        fontsize=10.5, color=_SUBTLE, loc="left", pad=14,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return fig


def main():
    rf_model = il.load_model_safe(f"{MODEL_DIR}/rf_model.joblib")
    test_df = pd.read_csv(f"{MODEL_DIR}/test_set.csv")

    # Use a manageable sample for SHAP (it can be slow on large datasets)
    sample_df = test_df.sample(n=min(500, len(test_df)), random_state=42)
    X_sample = sample_df[FEATURE_COLS]

    # Build the explainer once (this is the expensive step — it walks every
    # tree in the forest) and reuse it for both the sample and the single
    # local-example row below.
    explainer = build_explainer(rf_model)
    sv_positive_class, base_value = get_shap_values(explainer, X_sample)

    # --- 1. Global summary (beeswarm) plot ---
    fig = make_beeswarm_fig(sv_positive_class, X_sample)
    fig.savefig(f"{OUTPUT_DIR}/shap_summary_beeswarm.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # --- 2. Global mean |SHAP value| bar plot ---
    fig = make_bar_fig(sv_positive_class, X_sample)
    fig.savefig(f"{OUTPUT_DIR}/shap_importance_bar.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # --- 3. Local explanation for one example test case ---
    # Reuses sv_positive_class computed above (same sample) instead of
    # calling get_shap_values a second time — no need to touch the
    # explainer again for a row that's already in X_sample.
    example_idx = 0
    fig = make_waterfall_fig(
        sv_positive_class[example_idx],
        base_value,
        X_sample.iloc[example_idx].values,
        FEATURE_COLS,
    )
    fig.savefig(f"{OUTPUT_DIR}/shap_local_example.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("SHAP plots saved to:", OUTPUT_DIR)
    print(" - shap_summary_beeswarm.png  (global: feature effects across all predictions)")
    print(" - shap_importance_bar.png    (global: mean |SHAP value| ranking)")
    print(" - shap_local_example.png     (local: explanation for one test case)")


if __name__ == "__main__":
    main()
