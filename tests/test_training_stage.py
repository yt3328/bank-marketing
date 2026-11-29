"""Training-stage isolation checks use only the invented test CSV."""

import json
from pathlib import Path
import shutil

import pytest

from bank_marketing.data import (
    PREDICTOR_COLUMNS, create_split, encode_target, file_sha256, load_bank_data,
)
import run_analysis


@pytest.fixture
def training_project(tmp_path, monkeypatch):
    raw_path = tmp_path / "data/raw/bank.csv"
    raw_path.parent.mkdir(parents=True)
    shutil.copyfile(Path(__file__).parent / "fixtures/bank_sample.csv", raw_path)
    data = load_bank_data(raw_path)
    checksum = file_sha256(raw_path)
    split = create_split(data, checksum)
    (tmp_path / "data/provenance.json").write_text(json.dumps({"csv_sha256": checksum}))
    (tmp_path / "data/split_indices.json").write_text(json.dumps(split))
    monkeypatch.setattr(run_analysis, "PROJECT_ROOT", tmp_path)
    return tmp_path, data, split


def test_train_passes_only_saved_training_predictors_and_target(training_project, monkeypatch):
    root, data, split = training_project
    from bank_marketing import modeling

    def inspect_training(predictors, target, *, held_out_row_ids):
        assert predictors.index.tolist() == split["train_row_ids"]
        assert target.index.tolist() == split["train_row_ids"]
        assert tuple(predictors.columns) == PREDICTOR_COLUMNS
        assert predictors.index.is_unique
        assert set(predictors.index).isdisjoint(split["test_row_ids"])
        assert held_out_row_ids == split["test_row_ids"]
        assert target.equals(encode_target(data.loc[split["train_row_ids"]]))
        raise RuntimeError("Training inputs inspected before model selection.")

    monkeypatch.setattr(modeling, "run_model_comparison", inspect_training)
    with pytest.raises(RuntimeError, match="Training inputs inspected"):
        run_analysis.train()
    assert not (root / "outputs").exists()


@pytest.mark.parametrize("problem", ["missing", "overlap", "checksum"])
def test_bad_training_split_fails_before_output_replacement(training_project, monkeypatch, problem):
    root, _, split = training_project
    from bank_marketing import modeling

    split_path = root / "data/split_indices.json"
    if problem == "missing":
        split_path.unlink()
    else:
        if problem == "overlap":
            split["test_row_ids"][0] = split["train_row_ids"][0]
        else:
            split["source_sha256"] = "0" * 64
        split_path.write_text(json.dumps(split))
    existing_paths = [root / "outputs/model_selection.json", root / "outputs/tables/cv_results.csv"]
    for path in existing_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"previous successful output\n")

    def forbid_search(*args, **kwargs):
        pytest.fail("Model selection must not run with a missing or invalid saved split.")

    monkeypatch.setattr(modeling, "run_model_comparison", forbid_search)
    with pytest.raises((ValueError, FileNotFoundError), match="(?i)split|checksum"):
        run_analysis.train()
    for path in existing_paths:
        assert path.read_bytes() == b"previous successful output\n"
    assert split_path.exists() == (problem != "missing")
