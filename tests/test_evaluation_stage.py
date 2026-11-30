"""Evaluation prerequisite checks use only the invented test CSV and metadata."""

import json
from pathlib import Path
import shutil

import pandas as pd
import pytest

from bank_marketing.data import create_split, encode_target, file_sha256, load_bank_data
import run_analysis


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


@pytest.fixture
def evaluation_project(tmp_path, monkeypatch):
    raw_path = tmp_path / "data/raw/bank.csv"
    raw_path.parent.mkdir(parents=True)
    shutil.copyfile(Path(__file__).parent / "fixtures/bank_sample.csv", raw_path)
    data = load_bank_data(raw_path)
    checksum = file_sha256(raw_path)
    split = create_split(data, checksum)
    split_path = tmp_path / "data/split_indices.json"
    write_json(split_path, split)
    write_json(tmp_path / "data/provenance.json", {"csv_sha256": checksum})

    # Only fixture provenance/counts change; all four frozen configurations remain complete.
    selection_path = tmp_path / "outputs/model_selection.json"
    selection_path.parent.mkdir()
    selection = json.loads((run_analysis.CODE_ROOT / "outputs/model_selection.json").read_text())
    selection["source_sha256"] = checksum
    selection["saved_split_sha256"] = file_sha256(split_path)
    selection["training_row_count"] = len(split["train_row_ids"])
    training_target = encode_target(data.loc[split["train_row_ids"]])
    selection["training_class_counts"] = {
        str(label): int(count) for label, count in training_target.value_counts().sort_index().items()
    }
    write_json(selection_path, selection)
    monkeypatch.setattr(run_analysis, "PROJECT_ROOT", tmp_path)
    return tmp_path, data, split, selection


def test_evaluate_passes_exact_saved_training_and_test_rows(evaluation_project, monkeypatch):
    root, data, split, selection = evaluation_project
    from bank_marketing import evaluation

    def inspect_inputs(training, test, frozen_selection):
        pd.testing.assert_frame_equal(training, data.loc[split["train_row_ids"]])
        pd.testing.assert_frame_equal(test, data.loc[split["test_row_ids"]])
        assert training.index.is_unique and test.index.is_unique
        assert training.index.intersection(test.index).empty
        assert frozen_selection == selection
        raise RuntimeError("Evaluation partitions inspected before fitting.")

    monkeypatch.setattr(evaluation, "evaluate_frozen_models", inspect_inputs)
    before = {path: path.read_bytes() for path in (root / "outputs").rglob("*") if path.is_file()}
    with pytest.raises(RuntimeError, match="Evaluation partitions inspected"):
        run_analysis.evaluate()
    assert {path: path.read_bytes() for path in (root / "outputs").rglob("*") if path.is_file()} == before


@pytest.mark.parametrize("problem", [
    "missing_split", "overlapping_split", "split_source", "missing_selection",
    "source_checksum", "split_checksum", "predictors", "missing_family", "family_class",
    "preprocessing", "selected_model", "best_learned_model", "threshold", "ranking_rule",
    "source_hash", "missing_parameter", "fixed_parameter", "tuned_parameter", "training_count",
])
def test_inconsistent_prerequisites_preserve_existing_outputs(evaluation_project, monkeypatch, problem):
    root, _, split, selection = evaluation_project
    from bank_marketing import evaluation

    split_path = root / "data/split_indices.json"
    selection_path = root / "outputs/model_selection.json"
    if problem == "missing_split":
        split_path.unlink()
    elif problem in {"overlapping_split", "split_source"}:
        if problem == "overlapping_split":
            split["test_row_ids"][0] = split["train_row_ids"][0]
        else:
            split["source_sha256"] = "0" * 64
        write_json(split_path, split)
    elif problem == "missing_selection":
        selection_path.unlink()
    else:
        if problem == "source_checksum":
            selection["source_sha256"] = "0" * 64
        elif problem == "split_checksum":
            selection["saved_split_sha256"] = "0" * 64
        elif problem == "predictors":
            selection["input_predictors"].append("duration")
        elif problem == "missing_family":
            selection["family_winners"].pop("decision_tree")
        elif problem == "family_class":
            selection["family_winners"]["decision_tree"]["estimator_class"] = "RandomForestClassifier"
        elif problem == "preprocessing":
            selection["family_winners"]["logistic_regression"]["preprocessing_variant"] = "unscaled"
        elif problem == "selected_model":
            selection["selected_model"] = "logistic_regression"
        elif problem == "best_learned_model":
            selection["best_learned_model"] = "decision_tree"
        elif problem == "threshold":
            selection["final_evaluation_rules"]["classification_threshold"] = 0.4
        elif problem == "ranking_rule":
            selection["final_evaluation_rules"]["ranking_order"] = "p_yes descending; source_row_id descending"
        elif problem == "source_hash":
            selection["code_provenance"]["source_file_sha256"]["bank_marketing/preprocessing.py"] = "0" * 64
        elif problem == "missing_parameter":
            selection["family_winners"]["random_forest"]["estimator_parameters"].pop("bootstrap")
        elif problem == "fixed_parameter":
            selection["family_winners"]["random_forest"]["estimator_parameters"]["n_estimators"] = 201
        elif problem == "tuned_parameter":
            selection["family_winners"]["random_forest"]["tuned_parameters"]["min_samples_leaf"] = 2
        elif problem == "training_count":
            selection["training_row_count"] += 1
        write_json(selection_path, selection)

    for relative_path in ("outputs/evaluation_summary.json", "outputs/tables/test_metrics.csv"):
        path = root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"previous successful evaluation\n")
    before = {path: path.read_bytes() for path in (root / "outputs").rglob("*") if path.is_file()}

    def forbid_fitting(*args, **kwargs):
        pytest.fail("Evaluation must validate prerequisites before fitting.")

    monkeypatch.setattr(evaluation, "evaluate_frozen_models", forbid_fitting)
    with pytest.raises((ValueError, FileNotFoundError)):
        run_analysis.evaluate()
    assert {path: path.read_bytes() for path in (root / "outputs").rglob("*") if path.is_file()} == before
    assert split_path.exists() == (problem != "missing_split")


def test_historical_runner_hash_does_not_block_evaluation_extension(evaluation_project):
    root, data, split, selection = evaluation_project
    selection["code_provenance"]["source_file_sha256"]["run_analysis.py"] = "0" * 64
    write_json(root / "outputs/model_selection.json", selection)
    training, test, loaded_selection, provenance = run_analysis.load_evaluation_inputs()
    pd.testing.assert_frame_equal(training, data.loc[split["train_row_ids"]])
    pd.testing.assert_frame_equal(test, data.loc[split["test_row_ids"]])
    assert loaded_selection == selection
    assert isinstance(provenance, dict)
