"""Model-selection checks use invented fixture records and reduced test-only grids."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import ParameterGrid
from sklearn.utils.validation import check_is_fitted

from bank_marketing.data import encode_target, load_bank_data, select_predictors
from bank_marketing import modeling


@pytest.fixture
def training():
    data = load_bank_data(Path(__file__).parent / "fixtures/bank_sample.csv")
    data.index = pd.Index(np.arange(100, 150, 2), name="source_row_id")
    return select_predictors(data), encode_target(data)


def test_fixed_search_space_and_fresh_complete_pipelines():
    assert {
        family: len(ParameterGrid(grid))
        for family, grid in modeling.PARAMETER_GRIDS.items()
    } == {"baseline": 1, "logistic_regression": 6, "decision_tree": 12, "random_forest": 8}
    assert modeling.PARAMETER_GRIDS["logistic_regression"] == {
        "C": [0.1, 1.0, 10.0], "class_weight": [None, "balanced"],
    }
    assert modeling.PARAMETER_GRIDS["decision_tree"] == {
        "max_depth": [3, 5, None], "min_samples_leaf": [5, 20],
        "class_weight": [None, "balanced"],
    }
    assert modeling.PARAMETER_GRIDS["random_forest"] == {
        "max_depth": [5, None], "min_samples_leaf": [2, 10],
        "class_weight": [None, "balanced"],
    }
    expected_fixed = {
        "baseline": {"strategy": "prior"},
        "logistic_regression": {
            "solver": "liblinear", "penalty": "l2", "max_iter": 2000, "random_state": 42,
        },
        "decision_tree": {"random_state": 42},
        "random_forest": {
            "n_estimators": 200, "max_features": "sqrt", "random_state": 42, "n_jobs": 1,
        },
    }
    preprocessors = []
    for family in modeling.FAMILY_ORDER:
        pipeline = modeling.build_model_pipeline(family)
        classifier_parameters = pipeline.named_steps["classifier"].get_params()
        for parameter, value in expected_fixed[family].items():
            assert classifier_parameters[parameter] == value
        preprocessor = pipeline.named_steps["preprocessor"]
        numeric = preprocessor.named_steps["columns"].transformers[0][1]
        assert ("scaler" in numeric.named_steps) == (family == "logistic_regression")
        with pytest.raises(NotFittedError):
            check_is_fitted(preprocessor)
        preprocessors.append(preprocessor)
    assert len({id(preprocessor) for preprocessor in preprocessors}) == 4


def test_shared_folds_preserve_source_ids_and_partition_integrity(training):
    predictors, target = training
    splits, metadata = modeling.make_cv_folds(predictors, target, held_out_row_ids=[900, 902])
    assert metadata["n_splits"] == 5
    assert metadata["shuffle"] is True
    assert metadata["random_state"] == 42
    validation_ids = []
    for (fit_positions, validation_positions), fold in zip(splits, metadata["folds"]):
        fit_ids = predictors.index[fit_positions].tolist()
        fold_validation_ids = predictors.index[validation_positions].tolist()
        assert fold["fit_row_ids"] == fit_ids
        assert fold["validation_row_ids"] == fold_validation_ids
        assert set(fit_ids).isdisjoint(fold_validation_ids)
        assert set(fit_ids) | set(fold_validation_ids) == set(predictors.index)
        assert {900, 902}.isdisjoint(fit_ids + fold_validation_ids)
        assert set(target.iloc[fit_positions]) == {0, 1}
        assert set(target.iloc[validation_positions]) == {0, 1}
        validation_ids.extend(fold_validation_ids)
    assert sorted(validation_ids) == sorted(predictors.index)
    assert len(validation_ids) == len(set(validation_ids))
    repeated, _ = modeling.make_cv_folds(predictors, target, held_out_row_ids=[900, 902])
    for original, reproduced in zip(splits, repeated):
        np.testing.assert_array_equal(original[0], reproduced[0])
        np.testing.assert_array_equal(original[1], reproduced[1])


def test_folds_reject_a_held_out_identifier(training):
    predictors, target = training
    with pytest.raises(ValueError, match="(?i)held|test|overlap"):
        modeling.make_cv_folds(predictors, target, held_out_row_ids=[predictors.index[0]])


def test_fold_pipeline_learns_no_validation_only_categories_or_numeric_values(training):
    predictors, target = training
    splits, _ = modeling.make_cv_folds(predictors, target)
    fit_positions, validation_positions = splits[0]
    predictors = predictors.copy()
    predictors.loc[predictors.index[validation_positions], "job"] = "validation-only-job"
    predictors.loc[predictors.index[validation_positions], "balance"] = 10**9
    pipeline = clone(modeling.build_model_pipeline("logistic_regression"))
    pipeline.fit(predictors.iloc[fit_positions], target.iloc[fit_positions])
    preprocessor = pipeline.named_steps["preprocessor"]
    columns = preprocessor.named_steps["columns"]
    numeric = columns.named_transformers_["numeric"]
    balance_position = numeric.feature_names_in_.tolist().index("balance")
    assert numeric.named_steps["imputer"].statistics_[balance_position] == (
        predictors.iloc[fit_positions]["balance"].median()
    )
    assert numeric.named_steps["scaler"].mean_[balance_position] == (
        predictors.iloc[fit_positions]["balance"].mean()
    )
    assert not any("validation-only-job" in name for name in preprocessor.get_feature_names_out())
    width = len(preprocessor.get_feature_names_out())
    transformed = preprocessor.transform(predictors.iloc[validation_positions])
    assert transformed.shape == (len(validation_positions), width)
    assert np.isfinite(transformed).all()


def candidate(family, index, average_precision, roc_auc=0.75):
    return {
        "model_family": family, "candidate_index": index, "parameters": json.dumps({"C": index + 1}),
        "mean_average_precision": average_precision, "std_average_precision": 0.02,
        "mean_roc_auc": roc_auc, "std_roc_auc": 0.03,
    }


def test_exact_family_ties_allow_baseline_to_win():
    results = pd.DataFrame([
        candidate(family, 0, 0.4) for family in reversed(modeling.FAMILY_ORDER)
    ])
    comparison, selected, learned = modeling.select_winners(results)
    assert selected == "baseline"
    assert learned == "logistic_regression"
    assert comparison["model_family"].tolist() == list(modeling.FAMILY_ORDER)


def test_candidate_ties_choose_first_fixed_grid_candidate():
    results = pd.DataFrame([
        candidate("baseline", 0, 0.1),
        candidate("logistic_regression", 1, 0.4),
        candidate("logistic_regression", 0, 0.4),
        candidate("decision_tree", 0, 0.2),
        candidate("random_forest", 0, 0.3, roc_auc=0.99),
    ])
    comparison, selected, learned = modeling.select_winners(results)
    assert selected == learned == "logistic_regression"
    assert comparison.set_index("model_family").loc["logistic_regression", "candidate_index"] == 0


def test_selection_uses_unrounded_mean_average_precision():
    results = pd.DataFrame([
        candidate("baseline", 0, 0.1),
        candidate("logistic_regression", 0, 0.4000000000),
        candidate("logistic_regression", 1, 0.4000000001),
        candidate("decision_tree", 0, 0.2),
        candidate("random_forest", 0, 0.3, roc_auc=0.99),
    ])
    comparison, selected, _ = modeling.select_winners(results)
    assert selected == "logistic_regression"
    assert comparison.set_index("model_family").loc["logistic_regression", "candidate_index"] == 1


def test_baseline_predicts_majority_label_and_positive_class_prior(training):
    predictors, target = training
    pipeline = modeling.build_model_pipeline("baseline").fit(predictors, target)
    classifier = pipeline.named_steps["classifier"]
    positive_column = list(classifier.classes_).index(1)
    probabilities = pipeline.predict_proba(predictors)
    np.testing.assert_allclose(probabilities[:, positive_column], target.mean())
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    np.testing.assert_array_equal(pipeline.predict(predictors), np.zeros(len(target)))


def test_reduced_search_shares_folds_and_frozen_configs_reconstruct(training, monkeypatch):
    predictors, target = training
    grids = {
        "baseline": {}, "logistic_regression": {"C": [0.1], "class_weight": [None]},
        "decision_tree": {"max_depth": [3], "min_samples_leaf": [1], "class_weight": [None]},
        "random_forest": {
            "n_estimators": [3], "max_depth": [3], "min_samples_leaf": [1], "class_weight": [None],
        },
    }
    actual_search = modeling.GridSearchCV
    seen_folds = []

    def record_search(*args, **kwargs):
        seen_folds.append(kwargs["cv"])
        assert kwargs["refit"] == "average_precision"
        assert kwargs["error_score"] == "raise"
        return actual_search(*args, **kwargs)

    monkeypatch.setattr(modeling, "GridSearchCV", record_search)
    result = modeling.run_model_comparison(
        predictors, target, held_out_row_ids=[900, 902], parameter_grids=grids,
    )
    assert len(seen_folds) == 4
    assert all(folds is seen_folds[0] for folds in seen_folds)
    candidates = result["candidate_results"]
    assert len(candidates) == 4
    assert result["cv_fit_count"] == 20
    assert result["full_training_refit_count"] == 4
    score_columns = [column for column in candidates if "average_precision" in column or "roc_auc" in column]
    assert np.isfinite(candidates[score_columns].to_numpy()).all()
    assert len([column for column in score_columns if column.startswith("split")]) == 10
    for family, configuration in result["family_winners"].items():
        frozen = json.loads(json.dumps(configuration))
        pipeline = modeling.build_model_pipeline(family, frozen["estimator_parameters"])
        assert pipeline.named_steps["classifier"].get_params() == frozen["estimator_parameters"]
        assert frozen["preprocessing_variant"] == ("scaled" if family == "logistic_regression" else "unscaled")
        with pytest.raises(NotFittedError):
            check_is_fitted(pipeline.named_steps["preprocessor"])
        assert pipeline.fit(predictors, target).predict_proba(predictors).shape == (len(target), 2)
