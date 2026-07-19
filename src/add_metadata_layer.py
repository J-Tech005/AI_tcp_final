"""
add_metadata_layer.py
----------------------
Adds industrial-style contextual metadata (company, project, module,
feature, requirement, sprint, build version, test name, raw previous-
failure count) to the existing tcp_dataset.csv.

IMPORTANT — why this is a separate script and not folded into
generate_dataset.py: the original dataset's numeric columns
(complexity, avg_duration_sec, coverage_pct, exec_count_so_far,
hist_fail_rate, builds_since_last_fail, consecutive_passes,
fault_detected) are exactly what the trained model, the saved
test_set.csv, and every result reported in Chapter 4 are built on.
This script assigns metadata using its OWN independent random
generator (seeded separately) and never re-draws or reorders any
value from the original generation process, so the 9 original columns
are reproduced byte-for-byte identical to what's already on disk.
It only ADDS columns; it never modifies existing ones.

None of the new columns are added to FEATURE_COLS anywhere in the
codebase — they are context/display columns for the dashboard
(filtering, readability), not model inputs. This keeps every existing
model artifact, SHAP result, and evaluation number valid with zero
retraining.
"""

import os
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
DATA_PATH = os.path.join(BASE_DIR, "data", "tcp_dataset.csv")

METADATA_SEED = 4200  # independent of RANDOM_SEED used in generate_dataset.py

# --- synthetic industrial org structure -------------------------------
COMPANIES = {
    "NovaBank Technologies": ["PaymentsCore", "MobileBankingApp"],
    "OrbitLogistics Inc": ["FleetTrackingSystem", "WarehouseOptimizer"],
    "Cirrus Health Systems": ["PatientPortal", "ClaimsEngine"],
}

MODULES_BY_PROJECT = {
    "PaymentsCore": ["Authentication", "TransactionProcessing", "FraudDetection", "Reporting"],
    "MobileBankingApp": ["Login", "AccountOverview", "FundsTransfer", "PushNotifications"],
    "FleetTrackingSystem": ["GPSIngest", "RouteOptimization", "AlertsEngine"],
    "WarehouseOptimizer": ["InventorySync", "PickPathPlanner", "BarcodeScanning"],
    "PatientPortal": ["Scheduling", "MessagingCenter", "RecordsView"],
    "ClaimsEngine": ["ClaimIntake", "AdjudicationRules", "PayoutProcessing"],
}

FEATURE_SUFFIXES = ["Core Flow", "Edge Case", "Validation Rules"]


def build_test_case_metadata(test_ids: list[str], rng: np.random.Generator) -> pd.DataFrame:
    """Assign each distinct test_id a static company/project/module/etc.
    Deterministic given METADATA_SEED; independent of the main dataset RNG."""

    # Flatten (company, project, module) combinations into a single pool
    combos = []
    for company, projects in COMPANIES.items():
        for project in projects:
            for module in MODULES_BY_PROJECT[project]:
                combos.append((company, project, module))

    rows = []
    req_counters = {}
    for i, tid in enumerate(test_ids):
        company, project, module = combos[i % len(combos)]
        suffix = FEATURE_SUFFIXES[rng.integers(0, len(FEATURE_SUFFIXES))]
        feature = f"{module} - {suffix}"

        proj_code = "".join(w[0] for w in project.replace("_", " ").split())[:3].upper() or project[:3].upper()
        req_counters[project] = req_counters.get(project, 0) + rng.integers(1, 8)
        requirement_id = f"REQ-{proj_code}-{100 + req_counters[project]}"

        test_name = f"test_{module.lower()}_{tid.lower()}"

        rows.append({
            "test_id": tid,
            "company_name": company,
            "project_name": project,
            "module": module,
            "feature": feature,
            "requirement_id": requirement_id,
            "test_name": test_name,
        })

    return pd.DataFrame(rows)


def build_build_metadata(build_ids: list[int], rng: np.random.Generator) -> pd.DataFrame:
    """Assign each build_id a build_version and sprint label — shared by
    every test case executed within that build, since they belong to the
    same CI run of the same code version."""
    rows = []
    sprint_num = 1
    for i, bid in enumerate(sorted(build_ids)):
        major = 1 + (i // 30)
        minor = (i // 5) % 10
        patch = i % 5
        if i > 0 and i % 4 == 0:
            sprint_num += 1
        rows.append({
            "build_id": bid,
            "build_version": f"{major}.{minor}.{patch}",
            "sprint": f"Sprint-{sprint_num}",
            "regression_cycle": bid,  # friendlier alias of build_id, same value
        })
    return pd.DataFrame(rows)


def main():
    df = pd.read_csv(DATA_PATH)
    rng = np.random.default_rng(METADATA_SEED)

    test_ids = sorted(df["test_id"].unique())
    build_ids = sorted(df["build_id"].unique())

    test_meta = build_test_case_metadata(test_ids, rng)
    build_meta = build_build_metadata(build_ids, rng)

    enriched = df.merge(test_meta, on="test_id", how="left")
    enriched = enriched.merge(build_meta, on="build_id", how="left")

    # previous_failures: raw count of failures for this test case BEFORE
    # this build — genuinely different info from hist_fail_rate (which is
    # a Laplace-smoothed ratio). Recovered exactly from exec_count_so_far
    # and hist_fail_rate without touching the original RNG stream.
    raw_fail_count = (enriched["hist_fail_rate"] * (enriched["exec_count_so_far"] + 2) - 1).round().clip(lower=0)
    enriched["previous_failures"] = raw_fail_count.astype(int)

    # friendly alias column matching the requested schema naming;
    # identical values to avg_duration_sec, kept only for readability in
    # the dashboard / exports. FEATURE_COLS still points at avg_duration_sec.
    enriched["execution_time"] = enriched["avg_duration_sec"]

    # human-friendly alias of test_id, matching requested schema naming
    enriched["test_case_id"] = enriched["test_id"]

    # reorder: metadata first, then the original modeling columns, target last
    ordered_cols = [
        "company_name", "project_name", "module", "feature", "requirement_id",
        "build_version", "sprint", "regression_cycle",
        "test_case_id", "test_name",
        "build_id", "test_id",
        "complexity", "execution_time", "avg_duration_sec", "coverage_pct",
        "exec_count_so_far", "previous_failures", "hist_fail_rate",
        "builds_since_last_fail", "consecutive_passes",
        "fault_detected",
    ]
    enriched = enriched[ordered_cols]

    enriched.to_csv(DATA_PATH, index=False)
    print(f"Enriched dataset saved: {enriched.shape[0]} rows, {enriched.shape[1]} columns")
    print(f"Companies: {enriched['company_name'].nunique()}, "
          f"Projects: {enriched['project_name'].nunique()}, "
          f"Modules: {enriched['module'].nunique()}")
    print(enriched.head(3).to_string(index=False))


if __name__ == "__main__":
    main()
