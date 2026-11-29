"""Partition checks use the invented records in tests/fixtures, never project data."""

import json
from pathlib import Path
import shutil

import pytest

from bank_marketing.data import create_split, file_sha256, load_bank_data
from bank_marketing import eda
import run_analysis


@pytest.fixture
def synthetic_project(tmp_path, monkeypatch):
    raw_path = tmp_path / "data/raw/bank.csv"
    raw_path.parent.mkdir(parents=True)
    fixture = Path(__file__).parent / "fixtures/bank_sample.csv"
    shutil.copyfile(fixture, raw_path)
    data = load_bank_data(raw_path)
    original_split = create_split(data, file_sha256(raw_path))
    test_ids = original_split["test_row_ids"]
    data.loc[test_ids, "job"] = "test_partition_only"
    data.loc[test_ids, "balance"] = 999999
    data.to_csv(raw_path, sep=";", index=False)
    data = load_bank_data(raw_path)
    checksum = file_sha256(raw_path)
    split = create_split(data, checksum)
    (tmp_path / "data/provenance.json").write_text(json.dumps({"csv_sha256": checksum}))
    (tmp_path / "data/split_indices.json").write_text(json.dumps(split))
    monkeypatch.setattr(run_analysis, "PROJECT_ROOT", tmp_path)
    return tmp_path, data, split


def test_explore_summarizes_and_fits_only_saved_training_rows(synthetic_project, monkeypatch):
    root, data, split = synthetic_project
    observed = {}

    def capture_summaries(training, output_dir):
        observed["row_ids"] = training.index.tolist()
        observed.update(eda.summarize_training(training))
        output_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(eda, "save_training_eda", capture_summaries)
    run_analysis.explore()
    expected = data.loc[split["train_row_ids"]]
    assert observed["row_ids"] == split["train_row_ids"]
    assert observed["target_counts"]["records"].sum() == len(expected) == 20
    rates = observed["subscription_by_job"]
    assert "test_partition_only" not in set(rates["category"])
    assert rates["records"].sum() == 20
    assert rates["subscribers"].sum() == expected["y"].eq("yes").sum()
    summary = json.loads((root / "outputs/preprocessing_summary.json").read_text())
    assert summary["training_row_count"] == 20
    for preview in summary["previews"].values():
        assert preview["shape"][0] == 20
        assert preview["numeric_imputation_medians"]["balance"] == expected["balance"].median()
        assert not any("test_partition_only" in name for name in preview["feature_names"])


@pytest.mark.parametrize("split_problem", ["missing", "overlap", "checksum"])
def test_explore_rejects_bad_split_before_writing_outputs(synthetic_project, split_problem):
    root, _, split = synthetic_project
    split_path = root / "data/split_indices.json"
    if split_problem == "missing":
        split_path.unlink()
    else:
        if split_problem == "overlap":
            split["test_row_ids"][0] = split["train_row_ids"][0]
        else:
            split["source_sha256"] = "0" * 64
        split_path.write_text(json.dumps(split))
    sentinel = root / "outputs/preprocessing_summary.json"
    sentinel.parent.mkdir()
    sentinel.write_text("existing output")
    with pytest.raises((FileNotFoundError, ValueError), match="(?i)split|checksum"):
        run_analysis.explore()
    assert sentinel.read_text() == "existing output"
    assert list((root / "outputs").iterdir()) == [sentinel]
    assert split_path.exists() == (split_problem != "missing")


def test_rate_tables_keep_unknown_and_report_group_sizes():
    fixture = Path(__file__).parent / "fixtures/bank_sample.csv"
    data = load_bank_data(fixture)
    rates = eda.summarize_training(data)["subscription_by_job"]
    unknown = rates.set_index("category").loc["unknown"]
    assert unknown["records"] == 1
    assert unknown["subscribers"] == 1
    assert unknown["subscription_rate"] == 1.0
    assert rates["records"].sum() == len(data)
