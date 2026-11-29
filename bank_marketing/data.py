"""Load, audit, and partition the original UCI bank.csv without changing records."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


SOURCE_COLUMNS = (
    "age", "job", "marital", "education", "default", "balance", "housing",
    "loan", "contact", "day", "month", "duration", "campaign", "pdays",
    "previous", "poutcome", "y",
)
PREDICTOR_COLUMNS = (
    "age", "job", "marital", "education", "balance", "default", "housing",
    "loan", "pdays", "previous", "poutcome",
)
EXCLUDED_COLUMNS = ("contact", "day", "month", "duration", "campaign")
NUMERIC_COLUMNS = ("age", "balance", "day", "duration", "campaign", "pdays", "previous")
CATEGORY_VALUES = {
    "job": {"admin.", "unknown", "unemployed", "management", "housemaid",
            "entrepreneur", "student", "blue-collar", "self-employed", "retired",
            "technician", "services"},
    "marital": {"married", "divorced", "single"},
    "education": {"unknown", "secondary", "primary", "tertiary"},
    "default": {"yes", "no"},
    "housing": {"yes", "no"},
    "loan": {"yes", "no"},
    "contact": {"unknown", "telephone", "cellular"},
    "month": {"jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep",
              "oct", "nov", "dec"},
    "poutcome": {"unknown", "other", "failure", "success"},
}


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encode_target(data):
    labels = data["y"]
    if labels.isna().any() or labels.astype("string").str.strip().eq("").any():
        raise ValueError("Target y contains empty or missing values.")
    invalid = sorted(set(labels) - {"yes", "no"})
    if invalid:
        raise ValueError(f"Invalid target labels in y: {invalid}; expected yes or no.")
    return labels.map({"yes": 1, "no": 0}).astype("int64")


def load_bank_data(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Place the original bank.zip member bank.csv there."
        )
    # Check field counts before pandas can reinterpret surplus fields as an index.
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter=";", quotechar='"', strict=True)
        header = next(reader, [])
        missing = sorted(set(SOURCE_COLUMNS) - set(header))
        extra = sorted(set(header) - set(SOURCE_COLUMNS))
        if missing or extra or len(header) != len(set(header)):
            raise ValueError(
                f"Invalid original bank.csv schema: missing columns {missing}; "
                f"unexpected columns {extra}; header must contain 17 unique columns."
            )
        for row_number, fields in enumerate(reader, start=2):
            if len(fields) != len(header):
                raise ValueError(f"CSV record {row_number} has {len(fields)} fields; expected 17.")

    data = pd.read_csv(
        path, sep=";", quotechar='"', encoding="utf-8", dtype="string",
        keep_default_na=False, na_values=[""], skip_blank_lines=False,
    )
    if data.empty:
        raise ValueError("bank.csv contains no data records.")
    # Only empty/whitespace cells are missing; unknown remains an observed category.
    data = data.replace(r"^\s*$", pd.NA, regex=True)
    encode_target(data)
    for column in NUMERIC_COLUMNS:
        try:
            values = pd.to_numeric(data[column], errors="raise")
        except (ValueError, TypeError) as error:
            raise ValueError(f"Invalid numeric values in {column}: {error}") from error
        observed = values.dropna().to_numpy(dtype=float)
        if not np.isfinite(observed).all() or (observed % 1 != 0).any():
            raise ValueError(f"Invalid numeric values in {column}: expected finite integers.")
        bounds = np.iinfo("int64")
        if pd.api.types.is_integer_dtype(values):
            outside_bounds = values.lt(bounds.min).any() or values.gt(bounds.max).any()
        else:
            # The exclusive upper bound is exactly representable as a float.
            outside_bounds = (observed < -(2**63)).any() or (observed >= 2**63).any()
        if outside_bounds:
            raise ValueError(f"Invalid numeric values in {column}: outside signed 64-bit range.")
        data[column] = values.astype("Int64" if values.isna().any() else "int64")
    data.index = pd.RangeIndex(len(data), name="source_row_id")
    return data


def select_predictors(data):
    missing = sorted(set(PREDICTOR_COLUMNS) - set(data.columns))
    if missing:
        raise ValueError(f"Missing required predictor columns: {missing}")
    return data.loc[:, list(PREDICTOR_COLUMNS)].copy()


def audit_data(data):
    encode_target(data)
    counts = {label: int(data["y"].eq(label).sum()) for label in ("no", "yes")}
    anomalies = {
        "nonpositive_age": data["age"].le(0),
        "day_outside_1_to_31": ~data["day"].between(1, 31) & data["day"].notna(),
        "negative_duration": data["duration"].lt(0),
        "campaign_below_1": data["campaign"].lt(1),
        "pdays_below_minus_1": data["pdays"].lt(-1),
        "negative_previous": data["previous"].lt(0),
        "no_previous_contact_with_nonzero_previous": (
            data["pdays"].eq(-1) & data["previous"].ne(0)
        ),
        "previous_contact_with_zero_previous": (
            data["pdays"].ge(0) & data["previous"].eq(0)
        ),
    }
    unexpected = {
        column: sorted(set(data[column].dropna()) - allowed)
        for column, allowed in CATEGORY_VALUES.items()
    }
    summaries = data.loc[:, list(NUMERIC_COLUMNS)].describe().T
    numeric_summaries = {
        column: {
            statistic: None if pd.isna(value) else float(value)
            for statistic, value in row.items()
        }
        for column, row in summaries.iterrows()
    }
    return {
        "row_count": len(data),
        "column_count": len(data.columns),
        "columns": list(data.columns),
        "column_types": {column: str(dtype) for column, dtype in data.dtypes.items()},
        "target_counts": counts,
        "target_proportions": {label: count / len(data) for label, count in counts.items()},
        "missing_counts": {column: int(count) for column, count in data.isna().sum().items()},
        "unknown_counts": {
            column: int(data[column].eq("unknown").sum()) for column in CATEGORY_VALUES
        },
        "exact_duplicate_rows": int(data.loc[:, list(SOURCE_COLUMNS)].duplicated().sum()),
        "retained_predictor_duplicate_rows": int(select_predictors(data).duplicated().sum()),
        "pdays_no_previous_contact_rows": int(data["pdays"].eq(-1).sum()),
        "negative_balance_rows": int(data["balance"].lt(0).sum()),
        "numeric_summaries": numeric_summaries,
        "anomaly_counts": {name: int(mask.sum()) for name, mask in anomalies.items()},
        "unexpected_categories": unexpected,
        "interpretation": {
            "missing": "Empty or whitespace cells; literal unknown is counted separately.",
            "pdays": "-1 means no previous contact and is preserved, including in summaries.",
            "balance": "Negative account balances are retained as valid observed values.",
            "duplicates": "Extra identical rows across all 17 source columns (keep=first).",
            "predictor_matches": "Matching retained predictors do not establish duplicate records.",
        },
    }


def create_split(data, source_sha256, *, test_size=0.2, random_state=42):
    if not data.index.equals(pd.RangeIndex(len(data), name="source_row_id")):
        raise ValueError("Split requires zero-based source row identifiers assigned before splitting.")
    if data.loc[:, list(SOURCE_COLUMNS)].duplicated().any():
        raise ValueError(
            "Exact duplicate source records found. Resolve and document a grouping policy "
            "before finalizing the split; no records have been dropped."
        )
    target = encode_target(data)
    if target.nunique() != 2:
        raise ValueError("Stratified split requires both yes and no target classes.")
    train_ids, test_ids = train_test_split(
        data.index.to_numpy(), test_size=test_size, random_state=random_state,
        stratify=target,
    )
    partitions = {"train": train_ids.tolist(), "test": test_ids.tolist()}
    split = {
        "format_version": 1,
        "source_sha256": source_sha256,
        "row_count": len(data),
        "row_id_definition": "Zero-based CSV data-record position, excluding the header.",
        "random_state": random_state,
        "test_size": test_size,
        "method": "sklearn.model_selection.train_test_split(stratify=y)",
        "duplicate_policy": "Block exact source duplicates; retain matching predictor values.",
        "train_row_ids": partitions["train"],
        "test_row_ids": partitions["test"],
        "target_counts": {
            name: {label: int(data.loc[ids, "y"].eq(label).sum()) for label in ("no", "yes")}
            for name, ids in partitions.items()
        },
    }
    validate_split(split, data, source_sha256, test_size=test_size, random_state=random_state)
    return split


def validate_split(split, data, source_sha256, *, test_size=0.2, random_state=42):
    if split.get("source_sha256") != source_sha256:
        raise ValueError("Saved split source checksum mismatch; refusing to reuse it.")
    expected_metadata = {
        "format_version": 1, "row_count": len(data),
        "random_state": random_state, "test_size": test_size,
    }
    for field, value in expected_metadata.items():
        if split.get(field) != value:
            raise ValueError(f"Saved split {field} mismatch; refusing to reuse it.")
    train_ids = split.get("train_row_ids", [])
    test_ids = split.get("test_row_ids", [])
    if not isinstance(train_ids, list) or not isinstance(test_ids, list):
        raise ValueError("Saved split partitions must be lists of row identifiers.")
    if any(type(row_id) is not int for row_id in train_ids + test_ids):
        raise ValueError("Saved split row identifiers must be integers.")
    train_set, test_set = set(train_ids), set(test_ids)
    if len(train_set) != len(train_ids) or len(test_set) != len(test_ids):
        raise ValueError("Saved split contains repeated row identifiers.")
    if train_set & test_set:
        raise ValueError("Saved split partitions overlap.")
    if train_set | test_set != set(data.index):
        raise ValueError("Saved split partitions do not cover the source records exactly.")
    expected_train, expected_test = train_test_split(
        data.index.to_numpy(), test_size=test_size, random_state=random_state,
        stratify=encode_target(data),
    )
    if train_ids != expected_train.tolist() or test_ids != expected_test.tolist():
        raise ValueError("Saved split does not reproduce the requested stratified split.")
    actual_counts = {
        name: {label: int(data.loc[ids, "y"].eq(label).sum()) for label in ("no", "yes")}
        for name, ids in (("train", train_ids), ("test", test_ids))
    }
    if split.get("target_counts") != actual_counts:
        raise ValueError("Saved split target counts do not match the source records.")


def load_or_create_split(data, split_path, source_sha256, *, test_size=0.2, random_state=42):
    split_path = Path(split_path)
    if split_path.exists():
        split = json.loads(split_path.read_text(encoding="utf-8"))
        validate_split(split, data, source_sha256, test_size=test_size, random_state=random_state)
        return split
    split = create_split(data, source_sha256, test_size=test_size, random_state=random_state)
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
    return split
