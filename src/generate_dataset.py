"""
generate_dataset.py
--------------------
Generates a synthetic dataset of historical test case execution records
for the AI-Driven Test Case Prioritization (TCP) project.

Each row represents one execution of a test case in a past CI build.
Features are designed to reflect real regression-testing signals commonly
used in TCP literature (execution history, code coverage, complexity,
recency, and cost).

Target variable: `fault_detected` (1 if the test caught a fault in that
build, 0 otherwise). This is what the Random Forest model learns to
predict — tests more likely to detect faults should be ranked higher.
"""

import os
import numpy as np
import pandas as pd

RANDOM_SEED = 42
N_TEST_CASES = 300      # distinct test cases
N_BUILDS = 40            # historical CI builds simulated

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
OUTPUT_PATH = os.path.join(BASE_DIR, "data", "tcp_dataset.csv")


def generate_test_case_pool(n_test_cases: int, rng: np.random.Generator) -> pd.DataFrame:
    """Create static/slow-changing attributes for each test case."""
    test_ids = [f"TC_{i:04d}" for i in range(1, n_test_cases + 1)]

    # Code complexity of the module each test covers (cyclomatic-ish scale)
    complexity = rng.gamma(shape=2.0, scale=3.0, size=n_test_cases).round(1) + 1

    # Average execution duration in seconds (cost factor for APFDc)
    duration = rng.lognormal(mean=1.2, sigma=0.8, size=n_test_cases).round(2) + 0.1

    # Statement/branch coverage percentage this test contributes
    coverage_pct = np.clip(rng.normal(55, 20, n_test_cases), 2, 100).round(1)

    # Underlying "flakiness/fault-proneness" propensity per test (latent, not directly observed)
    fault_propensity = np.clip(rng.beta(a=1.5, b=6.0, size=n_test_cases), 0.01, 0.9)

    return pd.DataFrame({
        "test_id": test_ids,
        "complexity": complexity,
        "avg_duration_sec": duration,
        "coverage_pct": coverage_pct,
        "_fault_propensity": fault_propensity,  # latent var, used only for simulation
    })


def simulate_execution_history(pool: pd.DataFrame, n_builds: int, rng: np.random.Generator) -> pd.DataFrame:
    """
    Simulate n_builds worth of CI executions for every test case, generating
    the dynamic per-build features and the fault_detected label.
    """
    records = []

    # running trackers per test case
    last_fail_distance = {tid: rng.integers(1, 15) for tid in pool["test_id"]}
    total_runs = {tid: 0 for tid in pool["test_id"]}
    total_fails = {tid: 0 for tid in pool["test_id"]}
    consecutive_passes = {tid: 0 for tid in pool["test_id"]}

    for build_num in range(1, n_builds + 1):
        # simulate a code change "risk" level for this build (affects fault probability globally)
        build_risk = rng.uniform(0.3, 1.5)

        for _, row in pool.iterrows():
            tid = row["test_id"]

            # --- snapshot state BEFORE this build's outcome is known ---
            # these are the only values the model would actually have access
            # to at prioritization time (you can't know a test will fail
            # before you run it)
            exec_count_so_far = total_runs[tid]
            hist_fail_rate = (total_fails[tid] + 1) / (total_runs[tid] + 2)  # Laplace-smoothed
            builds_since_last_fail = min(last_fail_distance[tid], 50)
            consecutive_passes_so_far = consecutive_passes[tid]

            # probability this test detects a fault in this build
            base_prob = row["_fault_propensity"] * build_risk
            recency_boost = 1 / (1 + last_fail_distance[tid])  # tests that failed recently more likely to fail again
            fail_prob = np.clip(base_prob * 0.6 + recency_boost * 0.4, 0.01, 0.95)

            fault_detected = int(rng.random() < fail_prob)

            # --- update trackers AFTER recording pre-outcome features ---
            total_runs[tid] += 1
            if fault_detected:
                total_fails[tid] += 1
                last_fail_distance[tid] = 0
                consecutive_passes[tid] = 0
            else:
                last_fail_distance[tid] += 1
                consecutive_passes[tid] += 1

            records.append({
                "build_id": build_num,
                "test_id": tid,
                "complexity": row["complexity"],
                "avg_duration_sec": row["avg_duration_sec"],
                "coverage_pct": row["coverage_pct"],
                "exec_count_so_far": exec_count_so_far,
                "hist_fail_rate": round(hist_fail_rate, 4),
                "builds_since_last_fail": builds_since_last_fail,
                "consecutive_passes": consecutive_passes_so_far,
                "fault_detected": fault_detected,
            })

    return pd.DataFrame(records)


def main():
    rng = np.random.default_rng(RANDOM_SEED)

    pool = generate_test_case_pool(N_TEST_CASES, rng)
    dataset = simulate_execution_history(pool, N_BUILDS, rng)

    # drop the latent variable pool column before saving (not a real observed feature)
    dataset.to_csv(OUTPUT_PATH, index=False)

    print(f"Generated {len(dataset)} execution records "
          f"({N_TEST_CASES} test cases x {N_BUILDS} builds)")
    print(f"Fault detection rate: {dataset['fault_detected'].mean():.3f}")
    print(f"Saved to: {OUTPUT_PATH}")
    print("\nSample rows:")
    print(dataset.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
