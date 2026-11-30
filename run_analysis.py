"""Run the implemented stages of the Bank Marketing project."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import pandas as pd

from bank_marketing.data import (
    EXCLUDED_COLUMNS,
    PREDICTOR_COLUMNS,
    audit_data,
    encode_target,
    file_sha256,
    load_bank_data,
    load_or_create_split,
    select_predictors,
    validate_split,
)


PROJECT_ROOT = Path(__file__).resolve().parent
CODE_ROOT = Path(__file__).resolve().parent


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


def load_partitioned_data(stage):
    data, checksum, _ = load_source()
    split_path = PROJECT_ROOT / "data/split_indices.json"
    if not split_path.is_file():
        raise FileNotFoundError(
            f"{stage} requires existing data/split_indices.json; run prepare explicitly first."
        )
    split = json.loads(split_path.read_text(encoding="utf-8"))
    validate_split(split, data, checksum)
    return data, split, checksum


def load_training_partition(stage):
    data, split, checksum = load_partitioned_data(stage)
    return data.loc[split["train_row_ids"]].copy(), split, checksum


def explore():
    training, _, checksum = load_training_partition("Exploration")
    split_path = PROJECT_ROOT / "data/split_indices.json"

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


def train():
    training, split, checksum = load_training_partition("Training")

    from bank_marketing.modeling import run_model_comparison, save_comparison_figure

    source_files = (
        "run_analysis.py", "bank_marketing/data.py",
        "bank_marketing/preprocessing.py", "bank_marketing/modeling.py",
    )
    code_checksums = {path: file_sha256(CODE_ROOT / path) for path in source_files}
    starting_head = subprocess.run(
        ["git", "-C", str(CODE_ROOT), "rev-parse", "HEAD"],
        capture_output=True, text=True,
    )
    result = run_model_comparison(
        select_predictors(training), encode_target(training),
        held_out_row_ids=split["test_row_ids"],
    )
    if any(file_sha256(CODE_ROOT / path) != digest for path, digest in code_checksums.items()):
        raise ValueError("Modeling source changed during comparison; outputs have not been replaced.")
    split_checksum = file_sha256(PROJECT_ROOT / "data/split_indices.json")
    common = {
        "source_sha256": checksum,
        "saved_split_sha256": split_checksum,
        "training_row_count": len(training),
    }
    selection = {
        **common,
        "scope": "Training-only cross-validation and tuning; held-out evaluation pending.",
        "training_class_counts": {str(label): int(count) for label, count in encode_target(training).value_counts().sort_index().items()},
        "input_predictors": list(PREDICTOR_COLUMNS),
        "selected_model": result["selected_model"],
        "best_learned_model": result["best_learned_model"],
        "family_winners": result["family_winners"],
        "cv": {key: result["cv_folds"][key] for key in ("n_splits", "shuffle", "random_state")},
        "metrics": {"primary": "average_precision", "primary_label": "Average precision (AP)", "secondary": "roc_auc"},
        "selection_rules": {
            "criterion": "Highest unrounded mean validation average_precision.",
            "family_tie_order": ["baseline", "logistic_regression", "decision_tree", "random_forest"],
            "within_family_ties": "First candidate in the fixed ParameterGrid order.",
            "standard_deviation": "Population standard deviation across validation folds; fold-to-fold variation, not a confidence interval.",
        },
        "execution": {
            "candidate_count": len(result["candidate_results"]),
            "cv_fit_count": result["cv_fit_count"],
            "full_training_refit_count": result["full_training_refit_count"],
            "search_n_jobs": 1,
            "random_forest_n_jobs": 1,
            "estimator_random_state": 42,
            "convergence_warnings": result["convergence_warnings"],
            "convergence_policy": "ConvergenceWarning raises an error; no warnings are suppressed.",
        },
        "final_evaluation_rules": {
            "positive_class": {"source_label": "yes", "encoded_value": 1},
            "classification_threshold": 0.5,
            "positive_prediction_rule": "p_yes >= 0.5",
            "ranking_fraction": 0.2,
            "selection_size_rule": "ceil(0.2 * n)",
            "ranking_order": "p_yes descending; source_row_id ascending for score ties",
            "threshold_optimization": False,
        },
        "runtime": {
            "python": platform.python_version(),
            "packages": {package: version(package) for package in (
                "numpy", "pandas", "scikit-learn", "scipy", "joblib", "threadpoolctl", "matplotlib"
            )},
        },
        "code_provenance": {
            "source_file_sha256": code_checksums,
            "starting_git_head": starting_head.stdout.strip() if starting_head.returncode == 0 else None,
            "note": "Starting HEAD is context, not the executed revision; checksums identify the source used, including uncommitted changes.",
        },
    }
    outputs = PROJECT_ROOT / "outputs"
    (outputs / "tables").mkdir(parents=True, exist_ok=True)
    result["candidate_results"].to_csv(outputs / "tables/cv_results.csv", index=False)
    result["comparison"].to_csv(outputs / "tables/model_comparison.csv", index=False)
    (outputs / "cv_folds.json").write_text(
        json.dumps({**common, **result["cv_folds"]}, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (outputs / "model_selection.json").write_text(
        json.dumps(selection, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    save_comparison_figure(result["comparison"], outputs / "figures/cv_model_comparison.png")
    print(f"Compared {len(result['candidate_results'])} candidates using {len(training):,} saved training rows.")
    print(f"Completed {result['cv_fit_count']} validation fits and {result['full_training_refit_count']} full-training family refits.")
    print(result["comparison"].to_string(index=False))
    print(f"Selected overall: {result['selected_model']}; best learned model: {result['best_learned_model']}.")
    print("Saved training-only CV results and frozen configurations; no held-out predictions or metrics computed.")


def load_evaluation_inputs():
    data, split, checksum = load_partitioned_data("Evaluation")
    training = data.loc[split["train_row_ids"]].copy()
    selection_path = PROJECT_ROOT / "outputs/model_selection.json"
    if not selection_path.is_file():
        raise FileNotFoundError("Evaluation requires existing outputs/model_selection.json from training.")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if not isinstance(selection, dict):
        raise ValueError("Frozen model-selection metadata must be a JSON object.")
    split_checksum = file_sha256(PROJECT_ROOT / "data/split_indices.json")
    if selection.get("source_sha256") != checksum:
        raise ValueError("Frozen model-selection source checksum mismatch.")
    if selection.get("saved_split_sha256") != split_checksum:
        raise ValueError("Frozen model-selection split checksum mismatch.")
    if selection.get("input_predictors") != list(PREDICTOR_COLUMNS):
        raise ValueError("Frozen predictor allowlist mismatch.")
    expected_rules = {
        "positive_class": {"source_label": "yes", "encoded_value": 1},
        "classification_threshold": 0.5,
        "positive_prediction_rule": "p_yes >= 0.5",
        "ranking_fraction": 0.2,
        "selection_size_rule": "ceil(0.2 * n)",
        "ranking_order": "p_yes descending; source_row_id ascending for score ties",
        "threshold_optimization": False,
    }
    if selection.get("final_evaluation_rules") != expected_rules:
        raise ValueError("Frozen evaluation rules mismatch; threshold or ranking changes are not allowed.")
    code_provenance = selection.get("code_provenance")
    if not isinstance(code_provenance, dict) or not isinstance(code_provenance.get("source_file_sha256"), dict):
        raise ValueError("Frozen model-selection source hashes are missing or invalid.")
    recorded_hashes = code_provenance["source_file_sha256"]
    for path in ("bank_marketing/data.py", "bank_marketing/preprocessing.py", "bank_marketing/modeling.py"):
        if recorded_hashes.get(path) != file_sha256(CODE_ROOT / path):
            raise ValueError(f"Frozen source hash mismatch for {path}.")

    from bank_marketing.modeling import ESTIMATORS, FAMILY_ORDER, build_model_pipeline, select_winners

    winners = selection.get("family_winners", {})
    if not isinstance(winners, dict) or set(winners) != set(FAMILY_ORDER):
        raise ValueError("Frozen model-family mappings are incomplete or unexpected.")
    for family in FAMILY_ORDER:
        configuration = winners[family]
        if not isinstance(configuration, dict):
            raise ValueError(f"Invalid frozen configuration for {family}.")
        estimator_class, fixed = ESTIMATORS[family]
        variant = "scaled" if family == "logistic_regression" else "unscaled"
        if configuration.get("estimator_class") != estimator_class.__name__:
            raise ValueError(f"Frozen estimator class mismatch for {family}.")
        if configuration.get("preprocessing_variant") != variant:
            raise ValueError(f"Frozen preprocessing variant mismatch for {family}.")
        parameters = configuration.get("estimator_parameters")
        if not isinstance(parameters, dict):
            raise ValueError(f"Missing frozen estimator parameters for {family}.")
        try:
            reconstructed = build_model_pipeline(family, parameters).named_steps["classifier"]
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid frozen estimator parameters for {family}: {error}") from error
        if reconstructed.get_params(deep=False) != parameters:
            raise ValueError(f"Incomplete frozen estimator parameter dictionary for {family}.")
        if any(parameters.get(key) != value for key, value in fixed.items()):
            raise ValueError(f"Frozen fixed estimator settings mismatch for {family}.")
        tuned = configuration.get("tuned_parameters")
        if not isinstance(tuned, dict) or any(parameters.get(key) != value for key, value in tuned.items()):
            raise ValueError(f"Inconsistent frozen tuned parameters for {family}.")
    try:
        _, selected, learned = select_winners(pd.DataFrame([
            {**winners[family], "model_family": family} for family in FAMILY_ORDER
        ]))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid frozen CV-selection metadata: {error}") from error
    if selection.get("selected_model") != selected or selected != "random_forest":
        raise ValueError("Frozen CV-selected model identity mismatch; random_forest must remain selected.")
    if selection.get("best_learned_model") != learned:
        raise ValueError("Frozen best learned-model identity mismatch.")
    training_counts = {str(label): int(count) for label, count in encode_target(training).value_counts().sort_index().items()}
    if selection.get("training_row_count") != len(training) or selection.get("training_class_counts") != training_counts:
        raise ValueError("Frozen training partition counts mismatch.")
    test = data.loc[split["test_row_ids"]].copy()
    provenance = {
        "source_sha256": checksum,
        "saved_split_sha256": split_checksum,
        "model_selection_sha256": file_sha256(selection_path),
    }
    return training, test, selection, provenance


def evaluate():
    training, test, selection, provenance = load_evaluation_inputs()
    from bank_marketing.evaluation import evaluate_frozen_models, save_evaluation_figures

    source_files = (
        "run_analysis.py", "bank_marketing/evaluation.py", "bank_marketing/data.py",
        "bank_marketing/preprocessing.py", "bank_marketing/modeling.py",
    )
    code_checksums = {path: file_sha256(CODE_ROOT / path) for path in source_files}
    result = evaluate_frozen_models(training, test, selection)
    if any(file_sha256(CODE_ROOT / path) != digest for path, digest in code_checksums.items()):
        raise ValueError("Evaluation source changed during fitting; outputs have not been replaced.")
    counts = {}
    for name, partition in (("training", training), ("test", test)):
        counts[name] = {
            "rows": len(partition),
            "class_counts": {str(label): int(count) for label, count in encode_target(partition).value_counts().sort_index().items()},
        }
    summary = {
        **provenance,
        "scope": "Final held-out evaluation of the four frozen family winners; no search or threshold optimization.",
        "selected_model": selection["selected_model"],
        "selection_basis": "Frozen training-only CV average precision; unchanged by test results.",
        "partitions": counts,
        "full_training_refit_count": len(selection["family_winners"]),
        "applied_rules": selection["final_evaluation_rules"],
        "analytical_random_reference": result["random_reference"],
        "test_metrics": result["test_metrics"].to_dict(orient="records"),
        "top20_results": result["top20_results"].to_dict(orient="records"),
        "probability_csv": {"float_format": "%.17g", "read_csv_float_precision": "round_trip"},
        "runtime": {
            "python": platform.python_version(),
            "packages": {package: version(package) for package in (
                "numpy", "pandas", "scikit-learn", "scipy", "joblib", "threadpoolctl", "matplotlib"
            )},
        },
        "code_provenance": {
            "source_file_sha256": code_checksums,
            "training_source_file_sha256": selection["code_provenance"]["source_file_sha256"],
            "note": "New runner/evaluation hashes identify evaluation code; the historical training runner hash remains unchanged in model_selection.json.",
        },
    }
    outputs = PROJECT_ROOT / "outputs"
    (outputs / "tables").mkdir(parents=True, exist_ok=True)
    for key, filename in (
        ("predictions", "test_predictions.csv"), ("test_metrics", "test_metrics.csv"),
        ("top20_results", "top20_results.csv"), ("gains_curve", "test_gains_curve.csv"),
    ):
        result[key].to_csv(outputs / "tables" / filename, index=False, float_format="%.17g")
    (outputs / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    save_evaluation_figures(result, outputs)
    print(f"Refitted four frozen pipelines on {len(training):,} training rows; evaluated {len(test):,} held-out rows.")
    print(result["test_metrics"].to_string(index=False))
    print(result["top20_results"].to_string(index=False))
    print(f"CV-selected model remains {selection['selected_model']}; no new selection or tuning performed.")
    print("Wrote evaluation tables, summary, and four held-out figures.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=["prepare", "explore", "train", "evaluate"])
    args = parser.parse_args()
    try:
        {"prepare": prepare, "explore": explore, "train": train, "evaluate": evaluate}[args.stage]()
    except (OSError, ValueError) as error:
        parser.exit(1, f"{args.stage.capitalize()} failed: {error}\n")


if __name__ == "__main__":
    main()
