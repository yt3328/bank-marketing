"""Evaluate frozen training-selected pipelines and deterministic contact rankings."""

import math
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score, roc_curve,
)

from bank_marketing.data import encode_target, select_predictors
from bank_marketing.modeling import FAMILY_ORDER, build_model_pipeline


MODEL_LABELS = {
    "baseline": "Constant-prior baseline", "logistic_regression": "Logistic regression",
    "decision_tree": "Decision tree", "random_forest": "Random forest (CV-selected)",
}
MODEL_COLORS = {
    "baseline": "#777777", "logistic_regression": "#456A8A",
    "decision_tree": "#D56B35", "random_forest": "#2F8061",
}


def _probability_array(scores, expected_count):
    probabilities = np.asarray(scores, dtype=float)
    if probabilities.shape != (expected_count,):
        raise ValueError("Exactly one positive-class probability is required per record.")
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Positive-class probabilities must be finite and within [0, 1].")
    return probabilities


def positive_class_probability(fitted_pipeline, predictors):
    """Locate encoded yes=1 explicitly, including estimators with reversed classes."""
    classes = np.asarray(fitted_pipeline.classes_)
    positive_columns = np.flatnonzero(classes == 1)
    if len(positive_columns) != 1:
        raise ValueError("The fitted classifier must contain exactly one encoded positive class 1.")
    probabilities = np.asarray(fitted_pipeline.predict_proba(predictors), dtype=float)
    if probabilities.shape != (len(predictors), len(classes)):
        raise ValueError("Predicted probability rows or classes do not match the requested records.")
    return _probability_array(probabilities[:, positive_columns[0]], len(predictors))


def rank_predictions(predictions, fraction=0.2):
    """Rank by scores then source IDs; true labels never determine membership."""
    if predictions.empty or not 0 < fraction <= 1:
        raise ValueError("Ranking requires records and a fraction in (0, 1].")
    if predictions["source_row_id"].isna().any() or not predictions["source_row_id"].is_unique:
        raise ValueError("Ranking requires unique, nonmissing source row identifiers.")
    ranked = predictions.copy()
    ranked["p_yes"] = _probability_array(ranked["p_yes"], len(ranked))
    ranked = ranked.sort_values(
        ["p_yes", "source_row_id"], ascending=[False, True], kind="stable",
    ).reset_index(drop=True)
    ranked["y_pred"] = (ranked["p_yes"] >= 0.5).astype(int)
    ranked["rank"] = np.arange(1, len(ranked) + 1)
    ranked["selected_top20"] = ranked["rank"] <= math.ceil(fraction * len(ranked))
    return ranked


def classification_metrics(y_true, p_yes, threshold=0.5):
    """Use original scores for AP/ROC and the explicit >= rule for classification."""
    target = np.asarray(y_true)
    if target.ndim != 1 or set(target) != {0, 1}:
        raise ValueError("Held-out score metrics require both encoded target classes 0 and 1.")
    probabilities = _probability_array(p_yes, len(target))
    predicted = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(target, predicted, labels=[0, 1]).ravel()
    return {
        "average_precision": float(average_precision_score(target, probabilities)),
        "roc_auc": float(roc_auc_score(target, probabilities)),
        "precision": float(precision_score(target, predicted, zero_division=0)),
        "recall": float(recall_score(target, predicted, zero_division=0)),
        "f1": float(f1_score(target, predicted, zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def ranking_metrics(ranked):
    """Use the actual selected fraction so ceiling-based budgets retain correct lift."""
    count = len(ranked)
    selected = ranked.loc[ranked["selected_top20"]]
    total_subscribers = int(ranked["y_true"].sum())
    selected_count, subscribers = len(selected), int(selected["y_true"].sum())
    if not count or not selected_count:
        raise ValueError("Ranking metrics require a nonempty population and selection.")
    contact_fraction = selected_count / count
    capture = subscribers / total_subscribers if total_subscribers else 0.0
    return {
        "record_count": count, "total_subscribers": total_subscribers,
        "selected_count": selected_count, "selected_subscribers": subscribers,
        "contact_fraction": contact_fraction, "precision_at20": subscribers / selected_count,
        "capture_at20": capture, "lift_at20": capture / contact_fraction,
    }


def analytical_random_reference(y_true, selected_count):
    """Expected random-contact quantities, distinct from observed tied-score rankings."""
    target = np.asarray(y_true)
    if not len(target) or not 0 <= selected_count <= len(target):
        raise ValueError("Random reference requires records and a valid selected count.")
    prevalence, contact_fraction = float(target.mean()), selected_count / len(target)
    return {
        "record_count": len(target), "total_subscribers": int(target.sum()),
        "selected_count": int(selected_count), "contact_fraction": contact_fraction,
        "test_prevalence": prevalence, "expected_capture": contact_fraction,
        "expected_precision": prevalence, "expected_lift": 1.0,
        "expected_selected_subscribers": selected_count * prevalence,
    }


def _gains_curve(ranked, family):
    subscribers = np.r_[0, ranked["y_true"].to_numpy().cumsum()]
    selected_counts = np.arange(len(ranked) + 1)
    return pd.DataFrame({
        "model_family": family, "selected_count": selected_counts,
        "contact_fraction": selected_counts / len(ranked),
        "selected_subscribers": subscribers, "capture": subscribers / subscribers[-1],
    })


def evaluate_frozen_models(training, test, selection):
    """Refit saved configurations on training rows and evaluate the untouched test rows."""
    if training.empty or test.empty or not training.index.is_unique or not test.index.is_unique:
        raise ValueError("Evaluation requires nonempty partitions with unique source row identifiers.")
    if not training.index.intersection(test.index).empty:
        raise ValueError("Training and test identifiers must be disjoint.")
    training_predictors, test_predictors = select_predictors(training), select_predictors(test)
    training_target, test_target = encode_target(training), encode_target(test)
    if set(training_target) != {0, 1} or set(test_target) != {0, 1}:
        raise ValueError("Both encoded classes must occur in training and test partitions.")
    prediction_tables, metric_rows, ranking_rows, gains_tables = [], [], [], []
    for family in FAMILY_ORDER:
        parameters = selection["family_winners"][family]["estimator_parameters"]
        pipeline = build_model_pipeline(family, parameters)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                pipeline.fit(training_predictors, training_target)
        except ConvergenceWarning as error:
            raise ValueError(f"Frozen {family} did not converge; investigate without changing frozen settings.") from error
        probabilities = positive_class_probability(pipeline, test_predictors)
        predictions = pd.DataFrame({
            "model_family": family, "source_row_id": test.index.to_numpy(),
            "y_true": test_target.to_numpy(), "p_yes": probabilities,
        })
        ranked = rank_predictions(predictions)
        if len(ranked) != len(test) or set(ranked["source_row_id"]) != set(test.index):
            raise ValueError("Each saved test identifier must receive exactly one prediction.")
        prediction_tables.append(ranked)
        metric_rows.append({"model_family": family, **classification_metrics(test_target, probabilities)})
        ranking_rows.append({"model_family": family, **ranking_metrics(ranked)})
        gains_tables.append(_gains_curve(ranked, family))
    selected_count = ranking_rows[0]["selected_count"]
    return {
        "predictions": pd.concat(prediction_tables, ignore_index=True),
        "test_metrics": pd.DataFrame(metric_rows),
        "top20_results": pd.DataFrame(ranking_rows),
        "gains_curve": pd.concat(gains_tables, ignore_index=True),
        "random_reference": analytical_random_reference(test_target, selected_count),
        "selected_model": selection["selected_model"],
    }


def save_evaluation_figures(result, output_dir):
    """Draw four held-out figures from the same original-score prediction tables."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    figure_dir = Path(output_dir) / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    metrics = result["test_metrics"].set_index("model_family")
    figure, axis = plt.subplots(figsize=(8, 6), layout="constrained")
    for family in FAMILY_ORDER:
        records = result["predictions"].loc[result["predictions"]["model_family"].eq(family)]
        false_positive, true_positive, _ = roc_curve(records["y_true"], records["p_yes"])
        axis.plot(false_positive, true_positive, color=MODEL_COLORS[family],
                  label=f"{MODEL_LABELS[family]} (ROC-AUC={metrics.loc[family, 'roc_auc']:.3f})")
    axis.plot([0, 1], [0, 1], color="black", linestyle=":", label="Chance diagonal")
    axis.set(xlabel="False positive rate", ylabel="True positive rate",
             title="Frozen models — held-out test ROC", xlim=(0, 1), ylim=(0, 1.02))
    axis.legend(loc="lower right", fontsize=9)
    figure.savefig(figure_dir / "eval_roc_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 6), layout="constrained")
    for family in FAMILY_ORDER:
        records = result["predictions"].loc[result["predictions"]["model_family"].eq(family)]
        precision, recall, _ = precision_recall_curve(records["y_true"], records["p_yes"])
        axis.step(recall, precision, where="post", color=MODEL_COLORS[family],
                  label=f"{MODEL_LABELS[family]} (AP={metrics.loc[family, 'average_precision']:.3f})")
    prevalence = result["random_reference"]["test_prevalence"]
    axis.axhline(prevalence, color="black", linestyle=":", label=f"Test prevalence ({prevalence:.1%})")
    axis.set(xlabel="Recall", ylabel="Precision", title="Frozen models — held-out test precision–recall",
             xlim=(0, 1), ylim=(0, 1.02))
    axis.legend(loc="upper right", fontsize=9)
    figure.savefig(figure_dir / "eval_precision_recall.png", dpi=160, bbox_inches="tight")
    plt.close(figure)

    selected = result["selected_model"]
    selected_metrics = metrics.loc[selected]
    matrix = np.array([[selected_metrics.tn, selected_metrics.fp], [selected_metrics.fn, selected_metrics.tp]], dtype=int)
    figure, axis = plt.subplots(figsize=(6, 5), layout="constrained")
    heatmap = axis.imshow(matrix, cmap="Blues", vmin=0)
    figure.colorbar(heatmap, ax=axis, label="Test records")
    for (row, column), count in np.ndenumerate(matrix):
        axis.text(column, row, str(count), ha="center", va="center", fontsize=15,
                  color="white" if count > matrix.max() / 2 else "black")
    axis.set(xticks=[0, 1], xticklabels=["no (0)", "yes (1)"], yticks=[0, 1], yticklabels=["no (0)", "yes (1)"],
             xlabel="Predicted outcome (p_yes >= 0.5)", ylabel="Actual outcome",
             title="CV-selected random forest — held-out test")
    figure.savefig(figure_dir / "eval_random_forest_confusion.png", dpi=160, bbox_inches="tight")
    plt.close(figure)

    gains = result["gains_curve"].loc[result["gains_curve"]["model_family"].eq(selected)]
    top20 = result["top20_results"].set_index("model_family").loc[selected]
    figure, axis = plt.subplots(figsize=(8, 6), layout="constrained")
    axis.step(gains["contact_fraction"], gains["capture"], where="post", color=MODEL_COLORS[selected],
              label=MODEL_LABELS[selected])
    axis.plot([0, 1], [0, 1], color="black", linestyle="--", label="Analytical random-contact expectation")
    axis.scatter([top20.contact_fraction], [top20.capture_at20], color=MODEL_COLORS[selected], zorder=3)
    axis.axvline(top20.contact_fraction, color="#999999", linestyle=":")
    axis.annotate(
        f"{int(top20.selected_count)} contacts: {int(top20.selected_subscribers)}/{int(top20.total_subscribers)} subscribers\n"
        f"{top20.capture_at20:.1%} capture", (top20.contact_fraction, top20.capture_at20),
        xytext=(0.04, 0.75), textcoords="axes fraction",
        arrowprops={"arrowstyle": "->", "color": MODEL_COLORS[selected]},
        bbox={"facecolor": "white", "edgecolor": "#DDDDDD", "boxstyle": "round,pad=0.4"},
    )
    axis.xaxis.set_major_formatter(PercentFormatter(1))
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.set(xlabel="Fraction of held-out records selected", ylabel="Fraction of held-out subscribers captured",
             title="CV-selected random forest — held-out cumulative gains", xlim=(0, 1), ylim=(0, 1.02))
    axis.legend(loc="lower right", fontsize=9)
    figure.savefig(figure_dir / "eval_cumulative_gains.png", dpi=160, bbox_inches="tight")
    plt.close(figure)
