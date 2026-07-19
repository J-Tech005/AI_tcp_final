"""
apfdc_eval.py
-------------
Computes the prioritization-effectiveness metrics required by the
project proposal (Section 3.7 / Step 6-7):
  - APFD  (Average Percentage of Faults Detected, uniform cost)
  - APFDc (cost-aware APFD, weighted by execution time)
  - TTFF  (Time-to-First-Failure, in cost units)

Compared across the three baselines named in Step 6 of the proposal:
  1. Alphabetical ordering (by test_id)
  2. Random ordering
  3. AI-prioritized ordering (RF, RF cost-aware, and LR, for completeness)

APFD formula (Rothermel et al., 2001) — treats every test as unit cost:
    APFD = 1 - (TF_1 + TF_2 + ... + TF_m) / (n*m) + 1/(2n)

APFDc formula (Elbaum et al., 2002) — cost-aware version:
    APFDc = ( sum_{i=1}^{m} ( TF_i * (sum_{j=i}^{n} cost_j - 0.5*cost_i) ) )
            / ( sum_{k=1}^{n} cost_k * m )

Where:
  n = number of test cases
  m = number of faults detected (here: number of tests that detected
      a fault, i.e. fault_detected == 1)
  TF_i = position of the i-th fault-revealing test in the *prioritized*
         ordering (1-indexed)
  cost_j = execution cost (duration) of the test at position j

TTFF = cumulative execution cost consumed before the FIRST fault-revealing
test is reached in a given ordering. Lower TTFF = faster feedback = better.

Higher APFD/APFDc = faults detected earlier = better prioritization.
"""

import os
import numpy as np
import pandas as pd
import joblib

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


def apfd(order_df: pd.DataFrame, fault_col: str = "fault_detected") -> float:
    """
    Classic APFD (Rothermel et al., 2001): treats every test as equal cost.
    order_df must already be sorted in the execution order to evaluate.
    Returns np.nan if no faults are present (metric undefined).
    """
    n = len(order_df)
    faults = order_df[fault_col].to_numpy()
    fault_positions = np.where(faults == 1)[0]  # 0-indexed
    m = len(fault_positions)

    if m == 0 or n == 0:
        return np.nan

    tf_sum = sum(pos + 1 for pos in fault_positions)  # 1-indexed positions
    return 1 - (tf_sum / (n * m)) + 1 / (2 * n)


def apfdc(order_df: pd.DataFrame, cost_col: str = "avg_duration_sec",
          fault_col: str = "fault_detected") -> float:
    """
    Cost-aware APFD (Elbaum et al., 2002).
    order_df must already be sorted in the execution order to evaluate.
    Returns np.nan if no faults present or total cost is zero.

    Performance note: the original implementation summed `costs[pos:]` in a
    Python loop, once per fault — O(n * m). On a large or arbitrarily complex
    uploaded suite (many rows, many faults) that quadratic term dominates the
    whole evaluation pipeline. This is replaced with one reverse cumulative
    sum, giving the identical result in O(n): `suffix_cost[i]` is precomputed
    once as sum(costs[i:]) for every position, then just indexed at the
    fault positions instead of re-summed per fault.
    """
    costs = order_df[cost_col].to_numpy(dtype=float)
    faults = order_df[fault_col].to_numpy()
    total_cost = costs.sum()

    fault_positions = np.where(faults == 1)[0]  # 0-indexed positions
    m = len(fault_positions)

    if m == 0 or total_cost == 0:
        return np.nan

    suffix_cost = np.cumsum(costs[::-1])[::-1]  # suffix_cost[i] = sum(costs[i:])
    contrib = suffix_cost[fault_positions] - 0.5 * costs[fault_positions]

    return contrib.sum() / (total_cost * m)


def ttff(order_df: pd.DataFrame, cost_col: str = "avg_duration_sec",
         fault_col: str = "fault_detected") -> float:
    """
    Time-to-First-Failure: cumulative cost consumed before (and including)
    the first fault-revealing test in this ordering. Lower is better.
    Returns np.nan if this build has no faults.
    """
    costs = order_df[cost_col].to_numpy()
    faults = order_df[fault_col].to_numpy()
    fault_positions = np.where(faults == 1)[0]

    if len(fault_positions) == 0:
        return np.nan

    first_fault_pos = fault_positions[0]
    return costs[: first_fault_pos + 1].sum()


def score_suite(df: pd.DataFrame, rf_model, lr_model) -> pd.DataFrame:
    """
    Run both models ONCE over the entire suite (every build/batch together)
    and attach rf_score / lr_score / rf_cost_aware_score columns.

    Performance note: evaluating build-by-build used to call
    `model.predict_proba(...)` once per build — for a suite with hundreds
    of builds that's hundreds of small inference calls, each paying fixed
    per-call overhead (this dominates when individual builds are small,
    which is common on real, messy company suites where "build" grouping
    is uneven). Scoring the whole suite in one batched call and then
    grouping the already-scored rows removes that overhead entirely,
    regardless of how many builds/batches the suite contains.
    """
    df = df.copy()
    X = df[FEATURE_COLS]
    df["rf_score"] = rf_model.predict_proba(X)[:, 1]
    df["lr_score"] = lr_model.predict_proba(X)[:, 1]
    # Guard zero/near-zero duration values so cost-aware ranking never
    # divides by zero on a messy/real-world suite.
    safe_cost = df["avg_duration_sec"].replace(0, np.nan)
    df["rf_cost_aware_score"] = (df["rf_score"] / safe_cost).fillna(df["rf_score"])
    return df


def evaluate_build_scored(build_df: pd.DataFrame) -> dict:
    """
    Compute APFD, APFDc, and TTFF under every required ordering for one
    already-scored build (i.e. rf_score/lr_score/rf_cost_aware_score columns
    already exist — see score_suite). Use this instead of evaluate_build
    whenever you're evaluating many builds from the same suite.
    """
    orderings = {
        "alphabetical": build_df.sort_values("test_id"),
        "random_order": build_df.sample(frac=1, random_state=None),
        "rf_prioritized": build_df.sort_values("rf_score", ascending=False),
        "rf_cost_aware_prioritized": build_df.sort_values("rf_cost_aware_score", ascending=False),
        "lr_prioritized": build_df.sort_values("lr_score", ascending=False),
    }

    results = {}
    for name, df in orderings.items():
        results[f"apfd_{name}"] = apfd(df)
        results[f"apfdc_{name}"] = apfdc(df)
        results[f"ttff_{name}"] = ttff(df)
    return results


def evaluate_build(build_df: pd.DataFrame, rf_model, lr_model) -> dict:
    """
    Compute APFD, APFDc, and TTFF under every required ordering for one
    build. Convenience wrapper for evaluating a single build in isolation
    (e.g. the demo dashboard's per-build selector) — scores it, then
    delegates to evaluate_build_scored. For evaluating MANY builds from the
    same suite, call score_suite() once and use evaluate_build_scored() per
    group instead, to avoid re-running the models for every group.
    """
    scored = score_suite(build_df, rf_model, lr_model)
    return evaluate_build_scored(scored)


def main():
    rf_model = il.load_model_safe(f"{MODEL_DIR}/rf_model.joblib")
    lr_model = il.load_model_safe(f"{MODEL_DIR}/lr_model.joblib")
    test_df = pd.read_csv(f"{MODEL_DIR}/test_set.csv")

    scored_df = score_suite(test_df, rf_model, lr_model)  # one batched inference pass

    results = []
    for build_id, build_df in scored_df.groupby("build_id"):
        scores = evaluate_build_scored(build_df)
        scores["build_id"] = build_id
        scores["n_faults"] = build_df["fault_detected"].sum()
        results.append(scores)

    results_df = pd.DataFrame(results).set_index("build_id")
    summary = results_df.drop(columns="n_faults").mean(numeric_only=True)

    print("=== Per-build results (APFD / APFDc / TTFF for each ordering) ===")
    print(results_df.round(4).to_string())

    print("\n=== Mean scores across all test builds ===")
    print(summary.round(4).to_string())

    print("\nInterpretation: higher APFD/APFDc = faults found earlier; lower TTFF = faster first detection.")

    apfd_gain = summary["apfd_rf_cost_aware_prioritized"] - summary["apfd_random_order"]
    apfdc_gain = summary["apfdc_rf_cost_aware_prioritized"] - summary["apfdc_random_order"]
    ttff_gain = summary["ttff_random_order"] - summary["ttff_rf_cost_aware_prioritized"]

    print(f"\nRF cost-aware prioritization vs random ordering:")
    print(f"  APFD improvement:  {apfd_gain:+.4f} ({apfd_gain/summary['apfd_random_order']*100:+.1f}%)")
    print(f"  APFDc improvement: {apfdc_gain:+.4f} ({apfdc_gain/summary['apfdc_random_order']*100:+.1f}%)")
    print(f"  TTFF reduction:    {ttff_gain:+.4f} sec "
          f"({ttff_gain/summary['ttff_random_order']*100:+.1f}% faster to first fault)")

    apfd_gain_alpha = summary["apfd_rf_cost_aware_prioritized"] - summary["apfd_alphabetical"]
    print(f"\nRF cost-aware prioritization vs alphabetical ordering:")
    print(f"  APFD improvement:  {apfd_gain_alpha:+.4f} "
          f"({apfd_gain_alpha/summary['apfd_alphabetical']*100:+.1f}%)")

    results_df.to_csv(f"{OUTPUT_DIR}/apfdc_results_per_build.csv")
    summary.to_csv(f"{OUTPUT_DIR}/apfdc_summary.csv")
    print(f"\nSaved results to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

