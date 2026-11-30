"""Evaluation checks use hand-calculated examples and invented fixture records."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from bank_marketing import evaluation
from bank_marketing.data import PREDICTOR_COLUMNS, encode_target, load_bank_data
from bank_marketing.modeling import FAMILY_ORDER, build_model_pipeline


class ReversedClassScores:
    classes_ = np.array([1, 0])

    def __init__(self, scores):
        self.scores = np.asarray(scores)

    def predict_proba(self, predictors):
        assert len(predictors) == len(self.scores)
        return np.column_stack((self.scores, 1 - self.scores))

    def predict(self, predictors):
        pytest.fail("Frozen classification must use explicit probability thresholding.")


def test_positive_probability_locates_encoded_class_one():
    predictors = pd.DataFrame({"synthetic": [0, 1, 2]})
    pipeline = ReversedClassScores([0.2, 0.5, 0.9])
    np.testing.assert_array_equal(
        evaluation.positive_class_probability(pipeline, predictors), [0.2, 0.5, 0.9]
    )


@pytest.mark.parametrize("score", [np.nan, -0.01, 1.01])
def test_positive_probability_rejects_nonfinite_or_out_of_range_scores(score):
    with pytest.raises(ValueError, match="(?i)probab|finite|range"):
        evaluation.positive_class_probability(ReversedClassScores([score]), pd.DataFrame({"x": [1]}))


def test_threshold_includes_an_exact_half_probability():
    predictions = pd.DataFrame({
        "source_row_id": [4, 2, 7], "y_true": [1, 0, 1],
        "p_yes": [0.5, np.nextafter(0.5, 0), np.nextafter(0.5, 1)],
    })
    ranked = evaluation.rank_predictions(predictions).set_index("source_row_id")
    assert ranked.loc[4, "y_pred"] == 1
    assert ranked.loc[2, "y_pred"] == 0
    assert ranked.loc[7, "y_pred"] == 1


def test_saved_probabilities_roundtrip_without_changing_thresholds_or_ties(tmp_path):
    predictions = pd.DataFrame({
        "source_row_id": [6, 2, 5, 1, 4, 3], "y_true": [1, 0, 1, 0, 1, 0],
        "p_yes": [0.5, np.nextafter(0.5, 0), np.nextafter(0.5, 1), 0.1, 0.1, 0.9],
    })
    path = tmp_path / "synthetic_predictions.csv"
    predictions.to_csv(path, index=False, float_format="%.17g")
    restored = pd.read_csv(path, float_precision="round_trip")
    np.testing.assert_array_equal(restored["p_yes"], predictions["p_yes"])
    pd.testing.assert_frame_equal(
        evaluation.rank_predictions(restored), evaluation.rank_predictions(predictions)
    )


def test_known_confusion_counts_and_classification_metrics():
    actual = evaluation.classification_metrics(
        [1, 0, 1, 0, 1, 0], [0.9, 0.8, 0.5, 0.4, 0.2, 0.1]
    )
    assert {key: actual[key] for key in ("tn", "fp", "fn", "tp")} == {
        "tn": 2, "fp": 1, "fn": 1, "tp": 2,
    }
    for metric in ("precision", "recall", "f1", "roc_auc"):
        assert actual[metric] == pytest.approx(2 / 3)
    assert actual["average_precision"] == pytest.approx(34 / 45)


def test_constant_scores_keep_score_metric_ties_and_no_positive_predictions():
    actual = evaluation.classification_metrics([1, 0, 1, 0, 1, 0], [0.2] * 6)
    assert actual["average_precision"] == pytest.approx(0.5)
    assert actual["roc_auc"] == pytest.approx(0.5)
    assert actual["precision"] == actual["recall"] == actual["f1"] == 0
    assert (actual["tn"], actual["fp"], actual["fn"], actual["tp"]) == (3, 0, 3, 0)


@pytest.fixture
def ranking_example():
    return pd.DataFrame({
        "source_row_id": [60, 20, 40, 10, 50, 30],
        "y_true": [0, 1, 0, 1, 1, 0],
        "p_yes": [0.9, 0.9, 0.4, 0.1, 0.9, 0.2],
    })


def test_ranking_uses_source_id_ties_ceiling_and_actual_contact_fraction(ranking_example):
    original = ranking_example.copy(deep=True)
    ranked = evaluation.rank_predictions(ranking_example)
    assert ranked["source_row_id"].tolist() == [20, 50, 60, 40, 30, 10]
    assert ranked["rank"].tolist() == list(range(1, 7))
    assert ranked.loc[ranked["selected_top20"], "source_row_id"].tolist() == [20, 50]
    actual = evaluation.ranking_metrics(ranked)
    assert actual["selected_count"] == 2
    assert actual["selected_subscribers"] == 2
    assert actual["contact_fraction"] == pytest.approx(2 / 6)
    assert actual["precision_at20"] == 1
    assert actual["capture_at20"] == pytest.approx(2 / 3)
    assert actual["lift_at20"] == pytest.approx(2)
    pd.testing.assert_frame_equal(ranking_example, original)


def test_ranking_membership_is_independent_of_true_labels(ranking_example):
    changed = ranking_example.copy()
    changed["y_true"] = 1 - changed["y_true"]
    original = evaluation.rank_predictions(ranking_example)
    relabeled = evaluation.rank_predictions(changed)
    pd.testing.assert_frame_equal(
        original[["source_row_id", "rank", "selected_top20"]],
        relabeled[["source_row_id", "rank", "selected_top20"]],
    )


def test_random_contact_reference_reports_expected_fractional_quantities():
    reference = evaluation.analytical_random_reference([1, 0, 0, 0, 0, 0], 2)
    assert reference["expected_capture"] == pytest.approx(2 / 6)
    assert reference["expected_precision"] == pytest.approx(1 / 6)
    assert reference["expected_lift"] == 1
    assert reference["expected_selected_subscribers"] == pytest.approx(1 / 3)


@pytest.fixture
def synthetic_partitions_and_selection():
    data = load_bank_data(Path(__file__).parent / "fixtures/bank_sample.csv")
    training, test = data.iloc[:20].copy(), data.iloc[20:].copy()
    winners = {}
    for family in FAMILY_ORDER:
        overrides = {"n_estimators": 3} if family == "random_forest" else None
        classifier = build_model_pipeline(family, overrides).named_steps["classifier"]
        winners[family] = {
            "estimator_class": type(classifier).__name__,
            "estimator_parameters": classifier.get_params(deep=False),
            "preprocessing_variant": "scaled" if family == "logistic_regression" else "unscaled",
        }
    return training, test, {"family_winners": winners, "selected_model": "random_forest"}


def test_complete_frozen_configuration_roundtrips_to_fresh_pipeline(synthetic_partitions_and_selection):
    _, _, selection = synthetic_partitions_and_selection
    restored = json.loads(json.dumps(selection))
    for family, configuration in restored["family_winners"].items():
        pipeline = build_model_pipeline(family, configuration["estimator_parameters"])
        assert pipeline.named_steps["classifier"].get_params(deep=False) == configuration["estimator_parameters"]
        with pytest.raises(NotFittedError):
            check_is_fitted(pipeline.named_steps["preprocessor"])


def test_refits_only_training_and_never_reselects_using_test_scores(
    synthetic_partitions_and_selection, monkeypatch,
):
    training, test, selection = synthetic_partitions_and_selection
    untouched = deepcopy(selection)
    seen = []
    target = encode_target(test)

    def frozen_pipeline(family, parameters):
        assert parameters == selection["family_winners"][family]["estimator_parameters"]

        class FixedEvaluationPipeline(ReversedClassScores):
            def fit(self, predictors, outcome):
                assert predictors.index.tolist() == training.index.tolist()
                assert tuple(predictors.columns) == PREDICTOR_COLUMNS
                assert outcome.equals(encode_target(training))
                seen.append(family)
                return self

            def predict_proba(self, predictors):
                assert predictors.index.tolist() == test.index.tolist()
                assert tuple(predictors.columns) == PREDICTOR_COLUMNS
                return super().predict_proba(predictors)

        scores = np.where(target.to_numpy() == 1, 0.9, 0.1) if family == "logistic_regression" else np.full(len(test), 0.2)
        return FixedEvaluationPipeline(scores)

    monkeypatch.setattr(evaluation, "build_model_pipeline", frozen_pipeline)
    result = evaluation.evaluate_frozen_models(training, test, selection)
    assert seen == list(FAMILY_ORDER)
    assert result["selected_model"] == "random_forest"
    metrics = result["test_metrics"].set_index("model_family")
    assert metrics.loc["logistic_regression", "average_precision"] > metrics.loc["random_forest", "average_precision"]
    for _, rows in result["predictions"].groupby("model_family"):
        assert set(rows["source_row_id"]) == set(test.index)
        assert rows["source_row_id"].is_unique
        assert set(rows["source_row_id"]).isdisjoint(training.index)
        assert np.isfinite(rows["p_yes"]).all()
    for _, curve in result["gains_curve"].groupby("model_family"):
        assert curve.iloc[0]["contact_fraction"] == curve.iloc[0]["capture"] == 0
        assert curve.iloc[-1]["contact_fraction"] == curve.iloc[-1]["capture"] == 1
    assert selection == untouched
