"""Compare complete model pipelines using shared training-only validation folds."""

import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from bank_marketing.preprocessing import build_preprocessor


FAMILY_ORDER = ("baseline", "logistic_regression", "decision_tree", "random_forest")
PARAMETER_GRIDS = {
    "baseline": {},
    "logistic_regression": {"C": [0.1, 1.0, 10.0], "class_weight": [None, "balanced"]},
    "decision_tree": {
        "max_depth": [3, 5, None], "min_samples_leaf": [5, 20],
        "class_weight": [None, "balanced"],
    },
    "random_forest": {
        "max_depth": [5, None], "min_samples_leaf": [2, 10],
        "class_weight": [None, "balanced"],
    },
}
ESTIMATORS = {
    "baseline": (DummyClassifier, {"strategy": "prior"}),
    "logistic_regression": (LogisticRegression, {
        "solver": "liblinear", "penalty": "l2", "max_iter": 2000, "random_state": 42,
    }),
    "decision_tree": (DecisionTreeClassifier, {"random_state": 42}),
    "random_forest": (RandomForestClassifier, {
        "n_estimators": 200, "max_features": "sqrt", "random_state": 42, "n_jobs": 1,
    }),
}
SCORE_NAMES = ("average_precision", "roc_auc")


def build_model_pipeline(family, parameters=None):
    """Build a fresh pipeline, including a preprocessor to learn within each fold."""
    if family not in ESTIMATORS:
        raise ValueError(f"Unknown model family: {family}")
    estimator, fixed = ESTIMATORS[family]
    return Pipeline([
        ("preprocessor", build_preprocessor(scale_numeric=family == "logistic_regression")),
        ("classifier", estimator(**{**fixed, **(parameters or {})})),
    ])


def make_cv_folds(X, y, *, held_out_row_ids=(), n_splits=5, random_state=42):
    """Materialize shared folds and retain the original source identifiers."""
    if not isinstance(X, pd.DataFrame) or not X.index.is_unique:
        raise ValueError("CV predictors need a DataFrame with unique source row identifiers.")
    if not all(isinstance(row_id, (int, np.integer)) for row_id in X.index):
        raise ValueError("CV source row identifiers must be integers.")
    if isinstance(y, pd.Series) and not y.index.equals(X.index):
        raise ValueError("CV target index must match predictor row order exactly.")
    target = np.asarray(y)
    if len(target) != len(X) or set(target) != {0, 1}:
        raise ValueError("CV requires aligned binary targets encoded as 0 and 1.")
    row_ids = np.asarray(X.index, dtype=int)
    if set(row_ids) & set(held_out_row_ids):
        raise ValueError("Held-out test identifiers must not enter any CV fold.")
    if min(np.bincount(target.astype(int))) < n_splits:
        raise ValueError("Each target class needs at least n_splits training records.")
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = list(cv.split(X, target))
    validation_counts = np.zeros(len(X), dtype=int)
    assignments = []
    for fold, (fit_positions, validation_positions) in enumerate(splits):
        if set(fit_positions) & set(validation_positions):
            raise ValueError("CV fitting and validation rows overlap.")
        if set(fit_positions) | set(validation_positions) != set(range(len(X))):
            raise ValueError("Each CV fold must cover the complete training partition.")
        if any(set(target[positions]) != {0, 1} for positions in (fit_positions, validation_positions)):
            raise ValueError("Both classes must occur in every fitting and validation fold.")
        validation_counts[validation_positions] += 1
        assignments.append({
            "fold": fold,
            "fit_row_ids": row_ids[fit_positions].tolist(),
            "validation_row_ids": row_ids[validation_positions].tolist(),
            "fit_class_counts": {str(label): int((target[fit_positions] == label).sum()) for label in (0, 1)},
            "validation_class_counts": {str(label): int((target[validation_positions] == label).sum()) for label in (0, 1)},
        })
    if not np.all(validation_counts == 1):
        raise ValueError("Each training row must occur in validation exactly once.")
    return splits, {
        "n_splits": n_splits, "shuffle": True, "random_state": random_state,
        "folds": assignments,
    }


def select_winners(candidate_results):
    """Select using unrounded mean AP; stable candidate and family order break exact ties."""
    unknown = set(candidate_results["model_family"]) - set(FAMILY_ORDER)
    if unknown or candidate_results.empty:
        raise ValueError("Selection requires candidates from the defined model families.")
    if not np.isfinite(candidate_results["mean_average_precision"].to_numpy()).all():
        raise ValueError("Candidate mean average precision must be finite.")
    winners = []
    for family in FAMILY_ORDER:
        candidates = candidate_results.loc[candidate_results["model_family"].eq(family)]
        if not candidates.empty:
            candidates = candidates.sort_values("candidate_index", kind="stable")
            winners.append(candidates.iloc[np.argmax(candidates["mean_average_precision"].to_numpy())])
    comparison = pd.DataFrame(winners).reset_index(drop=True)
    selected = comparison.iloc[np.argmax(comparison["mean_average_precision"].to_numpy())]["model_family"]
    learned = comparison.loc[comparison["model_family"].ne("baseline")]
    best_learned = None if learned.empty else learned.iloc[
        np.argmax(learned["mean_average_precision"].to_numpy())
    ]["model_family"]
    return comparison, selected, best_learned


def _candidate_results(family, search, n_splits):
    rows = []
    for candidate_index, parameters in enumerate(search.cv_results_["params"]):
        tuned = {name.removeprefix("classifier__"): value for name, value in parameters.items()}
        row = {
            "model_family": family, "candidate_index": candidate_index,
            "parameters": json.dumps(tuned, sort_keys=True),
        }
        for score in SCORE_NAMES:
            for fold in range(n_splits):
                row[f"split{fold}_{score}"] = float(search.cv_results_[f"split{fold}_test_{score}"][candidate_index])
            for statistic in ("mean", "std"):
                row[f"{statistic}_{score}"] = float(search.cv_results_[f"{statistic}_test_{score}"][candidate_index])
        rows.append(row)
    return pd.DataFrame(rows)


def run_model_comparison(X, y, *, held_out_row_ids=(), parameter_grids=None, n_jobs=1):
    """Search the fixed grids on raw training inputs, then refit each family winner."""
    splits, cv_folds = make_cv_folds(X, y, held_out_row_ids=held_out_row_ids)
    grids = {**PARAMETER_GRIDS, **(parameter_grids or {})}
    if set(grids) != set(FAMILY_ORDER):
        raise ValueError("Parameter grids must refer only to the four defined model families.")
    results, fitted_winners = [], {}
    for family in FAMILY_ORDER:
        grid = {
            name if name.startswith("classifier__") else f"classifier__{name}": values
            for name, values in grids[family].items()
        }
        search = GridSearchCV(
            build_model_pipeline(family), grid, cv=splits,
            scoring={name: name for name in SCORE_NAMES}, refit="average_precision",
            error_score="raise", n_jobs=n_jobs, return_train_score=False,
        )
        # Fail explicitly on nonconvergence instead of publishing silently degraded fits.
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                search.fit(X, y)
        except ConvergenceWarning as error:
            raise ValueError(
                f"{family} did not converge. Investigate and document a numerical "
                "iteration-limit adjustment before rerunning."
            ) from error
        results.append(_candidate_results(family, search, len(splits)))
        fitted_winners[family] = search.best_estimator_.named_steps["classifier"]
    candidate_results = pd.concat(results, ignore_index=True)
    score_columns = [column for column in candidate_results if column.startswith(("split", "mean_", "std_"))]
    if not np.isfinite(candidate_results[score_columns].to_numpy()).all():
        raise ValueError("All candidate validation scores must be finite.")
    comparison, selected, best_learned = select_winners(candidate_results)
    family_winners = {}
    for row in comparison.to_dict(orient="records"):
        family = row["model_family"]
        estimator = fitted_winners[family]
        family_winners[family] = {
            "estimator_class": type(estimator).__name__,
            "estimator_parameters": estimator.get_params(deep=False),
            "tuned_parameters": json.loads(row["parameters"]),
            "preprocessing_variant": "scaled" if family == "logistic_regression" else "unscaled",
            "candidate_index": row["candidate_index"],
            **{f"{statistic}_{score}": row[f"{statistic}_{score}"]
               for score in SCORE_NAMES for statistic in ("mean", "std")},
        }
    return {
        "candidate_results": candidate_results, "comparison": comparison,
        "cv_folds": cv_folds, "family_winners": family_winners,
        "selected_model": selected, "best_learned_model": best_learned,
        "cv_fit_count": len(candidate_results) * len(splits),
        "full_training_refit_count": len(FAMILY_ORDER), "convergence_warnings": [],
    }


def save_comparison_figure(comparison, path, *, n_splits=5):
    """Plot primary-score means and fold standard deviations, not confidence intervals."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {
        "baseline": "Constant-prior baseline", "logistic_regression": "Logistic regression",
        "decision_tree": "Decision tree", "random_forest": "Random forest",
    }
    means = comparison["mean_average_precision"].to_numpy()
    deviations = comparison["std_average_precision"].to_numpy()
    figure, axis = plt.subplots(figsize=(9, 4.8), layout="constrained")
    axis.barh([labels[family] for family in comparison["model_family"]], means,
              xerr=deviations, capsize=4, color="#456A8A")
    padding = max(means + deviations) * 0.03
    for position, (mean, std) in enumerate(zip(means, deviations)):
        axis.text(mean + std + padding, position, f"{mean:.3f} ± {std:.3f}", va="center")
    axis.invert_yaxis()
    axis.set_xlim(0, min(1.05, max(means + deviations) * 1.4))
    axis.set(
        xlabel="Average precision (AP)\nWhiskers: ±1 fold standard deviation; not a confidence interval",
        title=f"Training-only model comparison ({n_splits}-fold CV)",
    )
    axis.spines[["top", "right"]].set_visible(False)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(figure)
