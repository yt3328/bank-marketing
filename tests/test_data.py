import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from bank_marketing.data import (
    PREDICTOR_COLUMNS,
    SOURCE_COLUMNS,
    audit_data,
    create_split,
    encode_target,
    load_bank_data,
    load_or_create_split,
    select_predictors,
)


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "bank_sample.csv"
FIXTURE_SHA256 = hashlib.sha256(FIXTURE_PATH.read_bytes()).hexdigest()


@pytest.fixture
def sample():
    return load_bank_data(FIXTURE_PATH)


def write_sample(frame, tmp_path):
    path = tmp_path / "synthetic_bank.csv"
    frame.to_csv(path, sep=";", index=False)
    return path


def test_loads_semicolon_fixture_and_encodes_target(sample):
    assert sample.shape == (25, 17)
    assert tuple(sample.columns) == SOURCE_COLUMNS
    assert sample.index.name == "source_row_id"
    assert sample.index.tolist() == list(range(25))
    assert pd.api.types.is_numeric_dtype(sample["balance"])
    assert sample["y"].value_counts().to_dict() == {"no": 20, "yes": 5}
    target = encode_target(sample)
    assert target.loc[0] == 1
    assert target.loc[1] == 0
    assert set(target.unique()) == {0, 1}


@pytest.mark.parametrize("change", ["missing", "extra"])
def test_rejects_wrong_schema(sample, tmp_path, change):
    if change == "missing":
        sample = sample.drop(columns="age")
    else:
        sample["row_id"] = sample.index
    with pytest.raises(ValueError, match="(?i)column|schema"):
        load_bank_data(write_sample(sample, tmp_path))


@pytest.mark.parametrize("label", ["maybe", "YES", "", "   "])
def test_rejects_invalid_or_missing_target(sample, tmp_path, label):
    sample.loc[0, "y"] = label
    with pytest.raises(ValueError, match="(?i)target|label|\\by\\b"):
        load_bank_data(write_sample(sample, tmp_path))


def test_rejects_invalid_numeric_value(sample, tmp_path):
    sample["age"] = sample["age"].astype("string")
    sample.loc[0, "age"] = "thirty"
    with pytest.raises(ValueError, match="(?i)numeric|age"):
        load_bank_data(write_sample(sample, tmp_path))


@pytest.mark.parametrize("value", ["9223372036854775808", "9.223372036854776e18"])
def test_rejects_numeric_overflow_without_wrapping(sample, tmp_path, value):
    sample["balance"] = sample["balance"].astype("string")
    sample.loc[0, "balance"] = value
    with pytest.raises(ValueError, match="(?i)numeric|range"):
        load_bank_data(write_sample(sample, tmp_path))


def test_selects_only_allowed_predictors(sample):
    sample["row_id"] = sample.index
    sample["source_row_id"] = sample.index
    predictors = select_predictors(sample)
    assert tuple(predictors.columns) == (
        "age", "job", "marital", "education", "balance", "default",
        "housing", "loan", "pdays", "previous", "poutcome",
    )
    assert tuple(predictors.columns) == PREDICTOR_COLUMNS
    assert predictors.index.equals(sample.index)
    predictors.loc[0, "balance"] = 999
    assert sample.loc[0, "balance"] == -150


def test_audit_distinguishes_unknown_missing_and_sentinel(sample, tmp_path):
    sample.loc[1, "job"] = ""
    sample.loc[1, "education"] = "   "
    sample["balance"] = sample["balance"].astype("Float64")
    sample.loc[1, "balance"] = pd.NA
    loaded = load_bank_data(write_sample(sample, tmp_path))
    audit = audit_data(loaded)
    assert loaded.loc[0, "job"] == "unknown"
    assert pd.isna(loaded.loc[1, "job"])
    assert loaded.loc[0, "pdays"] == -1
    assert loaded.loc[0, "balance"] == -150
    assert audit["unknown_counts"]["job"] == 1
    assert audit["missing_counts"]["job"] == 1
    assert audit["missing_counts"]["education"] == 1
    assert audit["missing_counts"]["balance"] == 1
    assert audit["pdays_no_previous_contact_rows"] == 13
    assert audit["exact_duplicate_rows"] == 0


def test_split_is_reproducible_disjoint_complete_and_stratified(sample):
    first = create_split(sample, FIXTURE_SHA256)
    second = create_split(sample, FIXTURE_SHA256)
    assert first == second
    train = first["train_row_ids"]
    test = first["test_row_ids"]
    assert len(train) == 20
    assert len(test) == 5
    assert len(train) == len(set(train))
    assert len(test) == len(set(test))
    assert set(train).isdisjoint(test)
    assert set(train) | set(test) == set(sample.index)
    assert sample.loc[train, "y"].value_counts().to_dict() == {"no": 16, "yes": 4}
    assert sample.loc[test, "y"].value_counts().to_dict() == {"no": 4, "yes": 1}
    assert first["random_state"] == 42
    assert first["source_sha256"] == FIXTURE_SHA256


def test_saved_split_is_reused_and_rejects_source_mismatch(sample, tmp_path):
    path = tmp_path / "split_indices.json"
    first = load_or_create_split(sample, path, FIXTURE_SHA256)
    assert json.loads(path.read_text()) == first
    assert load_or_create_split(sample, path, FIXTURE_SHA256) == first
    with pytest.raises(ValueError, match="(?i)checksum|sha256|source"):
        load_or_create_split(sample, path, "b" * 64)
    assert json.loads(path.read_text()) == first


def test_saved_split_rejects_corrupted_partitions(sample, tmp_path):
    path = tmp_path / "split_indices.json"
    saved = load_or_create_split(sample, path, FIXTURE_SHA256)
    saved["test_row_ids"][0] = saved["train_row_ids"][0]
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="(?i)partition|split|overlap|reproduc"):
        load_or_create_split(sample, path, FIXTURE_SHA256)


def test_exact_duplicates_block_split_but_matching_predictors_do_not(sample):
    matching_predictors = sample.copy()
    matching_predictors.loc[1, list(PREDICTOR_COLUMNS)] = sample.loc[
        0, list(PREDICTOR_COLUMNS)
    ]
    assert audit_data(matching_predictors)["retained_predictor_duplicate_rows"] == 1
    assert audit_data(matching_predictors)["exact_duplicate_rows"] == 0
    assert len(create_split(matching_predictors, FIXTURE_SHA256)["train_row_ids"]) == 20

    exact_duplicates = sample.copy()
    exact_duplicates.loc[1] = sample.loc[0]
    with pytest.raises(ValueError, match="(?i)duplicate"):
        create_split(exact_duplicates, FIXTURE_SHA256)
