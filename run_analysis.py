"""Run the implemented stages of the Bank Marketing project."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd

from bank_marketing.data import (
    EXCLUDED_COLUMNS,
    PREDICTOR_COLUMNS,
    audit_data,
    file_sha256,
    load_bank_data,
    load_or_create_split,
    select_predictors,
    validate_split,
)


PROJECT_ROOT = Path(__file__).resolve().parent


def load_source():
    raw_path = PROJECT_ROOT / "data/raw/bank.csv"
    checksum = file_sha256(raw_path) if raw_path.is_file() else None
    data = load_bank_data(raw_path)
    provenance_path = PROJECT_ROOT / "data/provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    if provenance["csv_sha256"] != checksum:
        raise ValueError("Raw CSV checksum differs from data/provenance.json; investigate the source file.")
    return data, checksum, provenance


def prepare():
    data, checksum, provenance = load_source()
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


def explore():
    data, checksum, _ = load_source()
    split_path = PROJECT_ROOT / "data/split_indices.json"
    if not split_path.is_file():
        raise FileNotFoundError(
            "Exploration requires existing data/split_indices.json; run prepare explicitly first."
        )
    split = json.loads(split_path.read_text(encoding="utf-8"))
    validate_split(split, data, checksum)
    training = data.loc[split["train_row_ids"]].copy()

    from bank_marketing.eda import save_training_eda
    from bank_marketing.preprocessing import build_preprocessor

    predictors = select_predictors(training)
    previews = {}
    for variant, scale_numeric in (("scaled", True), ("unscaled", False)):
        preprocessor = build_preprocessor(scale_numeric=scale_numeric)
        matrix = preprocessor.fit_transform(predictors)
        names = preprocessor.get_feature_names_out().tolist()
        if not np.isfinite(matrix).all() or matrix.shape[1] != len(names):
            raise ValueError(f"Invalid {variant} preprocessing preview: nonfinite values or feature mismatch.")
        numeric = preprocessor.named_steps["columns"].named_transformers_["numeric"]
        previews[variant] = {
            "shape": list(matrix.shape),
            "feature_names": names,
            "all_finite": True,
            "numeric_imputation_medians": dict(zip(
                numeric.feature_names_in_.tolist(), numeric.named_steps["imputer"].statistics_.tolist()
            )),
        }
    summary = {
        "scope": "Saved training partition only; diagnostic preprocessing previews, no classifiers fitted.",
        "source_sha256": checksum,
        "split_sha256": file_sha256(split_path),
        "training_row_count": len(training),
        "input_predictors": list(PREDICTOR_COLUMNS),
        "pdays_representation": {
            "days": "-1 and genuinely missing pdays become missing before training-fit median imputation.",
            "previously_contacted": "1 for nonnegative pdays; 0 otherwise.",
            "contact_history_missing": "1 only for genuinely missing pdays; distinguishes missing history from -1.",
        },
        "cross_validation": "Use fresh build_preprocessor instances inside each model pipeline and fold; never reuse these previews.",
        "previews": previews,
        "runtime": {
            "python": platform.python_version(),
            "packages": {package: version(package) for package in ("numpy", "pandas", "scikit-learn", "matplotlib")},
        },
    }
    outputs = PROJECT_ROOT / "outputs"
    save_training_eda(training, outputs)
    (outputs / "preprocessing_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Explored {len(training):,} saved training rows; no test rows used for EDA or preprocessing fits.")
    for variant, preview in previews.items():
        print(f"{variant.capitalize()} preview: {preview['shape'][0]:,} rows x {preview['shape'][1]} features; all finite.")
    print("Wrote outputs/tables/eda_*.csv, outputs/figures/eda_*.png, and outputs/preprocessing_summary.json.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=["prepare", "explore"])
    args = parser.parse_args()
    try:
        {"prepare": prepare, "explore": explore}[args.stage]()
    except (OSError, ValueError) as error:
        parser.exit(1, f"{args.stage.capitalize()} failed: {error}\n")


if __name__ == "__main__":
    main()
