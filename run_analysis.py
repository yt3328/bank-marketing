"""Run the implemented stages of the Bank Marketing project."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys

import pandas as pd

from bank_marketing.data import (
    EXCLUDED_COLUMNS,
    PREDICTOR_COLUMNS,
    audit_data,
    file_sha256,
    load_bank_data,
    load_or_create_split,
)


PROJECT_ROOT = Path(__file__).resolve().parent


def prepare():
    raw_path = PROJECT_ROOT / "data/raw/bank.csv"
    checksum = file_sha256(raw_path) if raw_path.is_file() else None
    data = load_bank_data(raw_path)
    provenance_path = PROJECT_ROOT / "data/provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    if provenance["csv_sha256"] != checksum:
        raise ValueError("Raw CSV checksum differs from data/provenance.json; investigate the source file.")

    split_path = PROJECT_ROOT / "data/split_indices.json"
    split = load_or_create_split(data, split_path, checksum)
    audit = audit_data(data)
    audit["source"] = {"path": "data/raw/bank.csv", "sha256": checksum, **provenance}
    audit["parsing"] = {
        "delimiter": ";", "quotechar": '"', "encoding": "utf-8",
        "missing_values": "Empty or whitespace cells only; no automatic NA string conversion.",
        "row_ids": "Zero-based source data-record positions in the index, excluding the header.",
    }
    audit["predictor_columns"] = list(PREDICTOR_COLUMNS)
    audit["excluded_predictor_columns"] = list(EXCLUDED_COLUMNS)
    audit["target_mapping"] = {"no": 0, "yes": 1}
    expected = {"row_count": 4521, "target_counts": {"no": 4000, "yes": 521}}
    audit["proposal_verification"] = {
        "expected": expected,
        "matches_observed": all(audit[key] == value for key, value in expected.items()),
    }
    audit["runtime"] = {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "executable": sys.executable,
        "packages": {
            package: version(package)
            for package in ("pandas", "numpy", "scikit-learn", "scipy", "joblib", "threadpoolctl", "pytest")
        },
    }
    outputs = PROJECT_ROOT / "outputs"
    (outputs / "tables").mkdir(parents=True, exist_ok=True)
    audit_path = outputs / "data_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    quality = pd.DataFrame([
        {
            "column": column,
            "dtype": audit["column_types"][column],
            "missing_count": audit["missing_counts"][column],
            "unknown_count": audit["unknown_counts"].get(column, 0),
            "pdays_minus_1_count": audit["pdays_no_previous_contact_rows"] if column == "pdays" else 0,
            "negative_balance_count": audit["negative_balance_rows"] if column == "balance" else 0,
        }
        for column in data.columns
    ])
    quality.to_csv(outputs / "tables/data_quality.csv", index=False)
    print(f"Prepared {len(data):,} records, {len(data.columns)} source columns, {len(PREDICTOR_COLUMNS)} allowed predictors.")
    print(f"Target counts: {audit['target_counts']}; proposal counts match: {audit['proposal_verification']['matches_observed']}")
    print(f"Missing cells: {sum(audit['missing_counts'].values())}; exact duplicate rows: {audit['exact_duplicate_rows']}")
    print(f"Train: {len(split['train_row_ids']):,} {split['target_counts']['train']}")
    print(f"Test: {len(split['test_row_ids']):,} {split['target_counts']['test']}; random_state={split['random_state']}")
    print(f"SHA-256: {checksum}")
    print("Saved/validated data/split_indices.json; wrote outputs/data_audit.json and outputs/tables/data_quality.csv.")
    if any(audit["anomaly_counts"].values()) or any(audit["unexpected_categories"].values()):
        print("Data anomalies found; inspect anomaly_counts and unexpected_categories in the audit.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=["prepare"])
    parser.parse_args()
    try:
        prepare()
    except (OSError, ValueError) as error:
        parser.exit(1, f"Preparation failed: {error}\n")


if __name__ == "__main__":
    main()
