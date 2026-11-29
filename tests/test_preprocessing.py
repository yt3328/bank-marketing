"""Preprocessing edge cases use the explicitly synthetic bank_sample fixture."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from bank_marketing.data import load_bank_data
from bank_marketing.preprocessing import build_preprocessor


@pytest.fixture
def sample():
    return load_bank_data(Path(__file__).parent / "fixtures" / "bank_sample.csv")


def transformed_frame(preprocessor, data):
    return pd.DataFrame(
        preprocessor.transform(data),
        columns=preprocessor.get_feature_names_out(),
        index=data.index,
    )


def test_pdays_distinguishes_no_contact_recorded_contact_and_missing_history(sample):
    training = sample.iloc[:5].copy()
    training["pdays"] = pd.array([-1, 0, 10, 30, pd.NA], dtype="Int64")
    preprocessor = build_preprocessor(scale_numeric=False).fit(training)
    transformed = transformed_frame(preprocessor, training)

    np.testing.assert_array_equal(transformed["numeric__pdays"], [10, 0, 10, 30, 10])
    np.testing.assert_array_equal(transformed["history__previously_contacted"], [0, 1, 1, 1, 0])
    np.testing.assert_array_equal(transformed["history__contact_history_missing"], [0, 0, 0, 0, 1])
    np.testing.assert_array_equal(transformed["numeric__balance"], training["balance"])
    assert transformed.loc[0, "numeric__balance"] == -150


def test_unknown_missing_and_unseen_categories_have_distinct_behavior(sample):
    training = sample.copy()
    training.loc[1, "job"] = pd.NA
    preprocessor = build_preprocessor(scale_numeric=False).fit(training)
    transformed = transformed_frame(preprocessor, training)
    assert transformed.loc[0, "categorical__job_unknown"] == 1
    assert transformed.loc[0, "categorical__job___missing__"] == 0
    assert transformed.loc[1, "categorical__job_unknown"] == 0
    assert transformed.loc[1, "categorical__job___missing__"] == 1

    validation = training.iloc[:2].copy()
    validation.loc[0, "job"] = "synthetic-unseen-job"
    validation.loc[1, "job"] = pd.NA
    result = transformed_frame(preprocessor, validation)
    job_columns = result.filter(like="categorical__job_")
    assert job_columns.loc[0].sum() == 0
    assert result.loc[1, "categorical__job___missing__"] == 1
    assert np.isfinite(result.to_numpy()).all()


def test_fitting_and_transforming_do_not_mutate_nullable_input(sample):
    sample["age"] = sample["age"].astype("Int64")
    sample.loc[0, "age"] = pd.NA
    sample.loc[1, "job"] = pd.NA
    original = sample.copy(deep=True)
    preprocessor = build_preprocessor()
    preprocessor.fit_transform(sample)
    preprocessor.transform(sample)
    pd.testing.assert_frame_equal(sample, original)


def test_excluded_target_and_identifier_columns_cannot_affect_features(sample):
    preprocessor = build_preprocessor(scale_numeric=False)
    expected = preprocessor.fit_transform(sample)
    changed = sample.copy()
    for column in ("contact", "day", "month", "duration", "campaign", "y"):
        changed[column] = "synthetic-ignored-value"
    changed["row_id"] = np.arange(len(sample)) + 1000
    changed["source_row_id"] = np.arange(len(sample)) + 2000
    changed["previously_contacted"] = 999
    changed["contact_history_missing"] = 999

    np.testing.assert_array_equal(preprocessor.transform(changed), expected)
    refitted = build_preprocessor(scale_numeric=False)
    np.testing.assert_array_equal(refitted.fit_transform(changed), expected)
    np.testing.assert_array_equal(refitted.get_feature_names_out(), preprocessor.get_feature_names_out())
    assert not any("row_id" in name or name.endswith("__y") for name in preprocessor.get_feature_names_out())


@pytest.mark.parametrize("scale_numeric", [True, False])
def test_variants_have_finite_outputs_correct_names_and_preserve_row_order(sample, scale_numeric):
    training = sample.iloc[[4, 0, 3, 1, 2]].copy()
    preprocessor = build_preprocessor(scale_numeric=scale_numeric).fit(training)
    transformed = transformed_frame(preprocessor, training)
    assert transformed.shape[0] == len(training)
    assert transformed.shape[1] == len(preprocessor.get_feature_names_out())
    assert transformed.columns.is_unique
    assert transformed.shape[1] > 11
    assert np.isfinite(transformed.to_numpy()).all()

    if scale_numeric:
        np.testing.assert_allclose(transformed["numeric__balance"].mean(), 0, atol=1e-12)
        np.testing.assert_allclose(transformed["numeric__balance"].std(ddof=0), 1, atol=1e-12)
    else:
        np.testing.assert_array_equal(transformed["numeric__balance"], training["balance"])
    np.testing.assert_allclose(
        preprocessor.transform(training.iloc[::-1]), transformed.to_numpy()[::-1]
    )


def test_validation_transform_does_not_change_learned_statistics_or_vocabulary(sample):
    training = sample.copy()
    training["balance"] = training["balance"].astype("Int64")
    training.loc[0, "balance"] = pd.NA
    training.loc[1, "education"] = pd.NA
    preprocessor = build_preprocessor().fit(training)
    columns = preprocessor.named_steps["columns"]
    numeric = columns.named_transformers_["numeric"]
    encoder = columns.named_transformers_["categorical"].named_steps["encoder"]
    imputation_before = numeric.named_steps["imputer"].statistics_.copy()
    scaler = numeric.named_steps["scaler"]
    scaling_before = {
        attribute: np.array(getattr(scaler, attribute), copy=True)
        for attribute in ("mean_", "var_", "scale_", "n_samples_seen_")
    }
    categories_before = [categories.copy() for categories in encoder.categories_]

    validation = training.iloc[:3].copy()
    validation["balance"] = [10**9, -(10**9), pd.NA]
    validation["pdays"] = pd.array([99999, -1, pd.NA], dtype="Int64")
    validation["job"] = ["validation-only-a", "validation-only-b", pd.NA]
    transformed = preprocessor.transform(validation)
    assert np.isfinite(transformed).all()
    np.testing.assert_array_equal(numeric.named_steps["imputer"].statistics_, imputation_before)
    for attribute, before in scaling_before.items():
        np.testing.assert_array_equal(getattr(scaler, attribute), before)
    for categories, before in zip(encoder.categories_, categories_before):
        np.testing.assert_array_equal(categories, before)
    assert not any("validation-only" in name for name in preprocessor.get_feature_names_out())


def test_factory_returns_fresh_unfitted_cloneable_instances(sample):
    first = build_preprocessor()
    second = build_preprocessor()
    assert first is not second
    first.fit(sample)
    with pytest.raises(NotFittedError):
        check_is_fitted(second)
    copied = clone(first)
    with pytest.raises(NotFittedError):
        check_is_fitted(copied)
    np.testing.assert_allclose(copied.fit_transform(sample), first.transform(sample))


def test_entirely_missing_training_columns_keep_features_and_finite_outputs(sample):
    sample["pdays"] = pd.array([pd.NA] * len(sample), dtype="Int64")
    sample["job"] = pd.Series(pd.NA, index=sample.index, dtype="string")
    preprocessor = build_preprocessor(scale_numeric=False).fit(sample)
    transformed = transformed_frame(preprocessor, sample)
    assert np.isfinite(transformed.to_numpy()).all()
    np.testing.assert_array_equal(transformed["numeric__pdays"], 0)
    np.testing.assert_array_equal(transformed["history__previously_contacted"], 0)
    np.testing.assert_array_equal(transformed["history__contact_history_missing"], 1)
    np.testing.assert_array_equal(transformed["categorical__job___missing__"], 1)
