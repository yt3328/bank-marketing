"""Reusable preprocessing to fit inside each training fold's model pipeline."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from bank_marketing.data import PREDICTOR_COLUMNS, select_predictors


NUMERIC_FEATURES = ("age", "balance", "pdays", "previous")
CATEGORICAL_FEATURES = (
    "job", "marital", "education", "default", "housing", "loan", "poutcome",
)
HISTORY_FEATURES = ("previously_contacted", "contact_history_missing")
MISSING_CATEGORY = "__missing__"


class BankPredictorTransformer(TransformerMixin, BaseEstimator):
    """Select the allowlist and distinguish no prior contact from missing history."""

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Bank preprocessing requires a pandas DataFrame with named predictors.")
        select_predictors(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = len(X.columns)
        return self

    def transform(self, X):
        check_is_fitted(self, "feature_names_in_")
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Bank preprocessing requires a pandas DataFrame with named predictors.")
        predictors = select_predictors(X)
        for column in NUMERIC_FEATURES:
            predictors[column] = pd.to_numeric(predictors[column], errors="raise").to_numpy(
                dtype=float, na_value=np.nan,
            )

        pdays = predictors["pdays"]
        if (pdays.lt(0) & pdays.ne(-1)).any():
            raise ValueError("pdays must be -1, nonnegative, or missing.")
        predictors["previously_contacted"] = pdays.ge(0).astype(float)
        predictors["contact_history_missing"] = pdays.isna().astype(float)
        predictors["pdays"] = pdays.mask(pdays.eq(-1), np.nan)

        # sklearn 1.6 expects ordinary np.nan, rather than pandas nullable scalars.
        for column in CATEGORICAL_FEATURES:
            values = predictors[column].astype(object)
            predictors[column] = values.where(values.notna(), np.nan)
        return predictors

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_in_")
        return np.asarray(PREDICTOR_COLUMNS + HISTORY_FEATURES, dtype=object)


def build_preprocessor(scale_numeric=True):
    """Return a fresh, unfitted pipeline; category vocabularies and medians learn at fit."""
    numeric_steps = [
        # An entirely missing training column has no median; sklearn retains it as zero.
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    categorical = Pipeline([
        ("imputer", SimpleImputer(
            strategy="constant", fill_value=MISSING_CATEGORY, keep_empty_features=True,
        )),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    columns = ColumnTransformer([
        ("numeric", Pipeline(numeric_steps), list(NUMERIC_FEATURES)),
        ("categorical", categorical, list(CATEGORICAL_FEATURES)),
        ("history", "passthrough", list(HISTORY_FEATURES)),
    ], remainder="drop")
    return Pipeline([
        ("prepare", BankPredictorTransformer()),
        ("columns", columns),
    ])
