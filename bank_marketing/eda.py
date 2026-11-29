"""Summaries and figures for the saved training partition only."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from bank_marketing.data import encode_target, select_predictors


OUTCOME_COLORS = {"no": "#456A8A", "yes": "#D56B35"}


def _category_rates(training, column, target):
    grouped = pd.DataFrame({
        "category": training[column].fillna("__missing__"),
        "subscriber": target,
    }).groupby("category", observed=True)["subscriber"]
    table = grouped.agg(records="size", subscribers="sum").reset_index()
    table["subscription_rate"] = table["subscribers"] / table["records"]
    return table


def _numeric_summary(training, column):
    rows = []
    for outcome in ("no", "yes"):
        values = training.loc[training["y"].eq(outcome), column]
        summary = values.describe()
        row = {
            "outcome": outcome, "records": len(values),
            "nonmissing_records": int(values.count()),
            "mean": summary["mean"], "std": summary["std"],
            "min": summary["min"], "25%": summary["25%"],
            "median": summary["50%"], "75%": summary["75%"],
            "max": summary["max"],
        }
        if column == "balance":
            row["negative_balances"] = int(values.lt(0).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_training(training):
    """Summarize only the supplied training rows without changing them."""
    if training.empty:
        raise ValueError("Exploration requires a nonempty training partition.")
    select_predictors(training)
    target = encode_target(training)
    counts = training["y"].value_counts().reindex(["no", "yes"], fill_value=0)
    target_table = pd.DataFrame({"outcome": counts.index, "records": counts.values})
    target_table["proportion"] = target_table["records"] / len(training)
    return {
        "target_counts": target_table,
        "subscription_by_job": _category_rates(training, "job", target),
        "subscription_by_poutcome": _category_rates(training, "poutcome", target),
        "age_by_outcome": _numeric_summary(training, "age"),
        "balance_by_outcome": _numeric_summary(training, "balance"),
    }


def _save_figure(figure, path):
    figure.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _plot_target(table, row_count, path):
    figure, axis = plt.subplots(figsize=(7, 4.5), layout="constrained")
    bars = axis.bar(table["outcome"], table["records"],
                    color=[OUTCOME_COLORS[value] for value in table["outcome"]])
    labels = [f"{row.records:,} ({row.proportion:.1%})" for row in table.itertuples()]
    axis.bar_label(bars, labels=labels, padding=5)
    axis.set_ylim(0, table["records"].max() * 1.18)
    axis.set(xlabel="Term-deposit subscription outcome", ylabel="Training records",
             title=f"Subscription target — training only (n={row_count:,})")
    axis.spines[["top", "right"]].set_visible(False)
    _save_figure(figure, path)


def _plot_rates(table, column, row_count, path):
    ordered = table.sort_values(["subscription_rate", "category"], kind="stable")
    figure, axis = plt.subplots(figsize=(9, max(4, 0.46 * len(table) + 1.8)),
                                layout="constrained")
    labels = [f"{row.category}  (n={row.records:,})" for row in ordered.itertuples()]
    bars = axis.barh(labels, ordered["subscription_rate"], color="#456A8A")
    axis.bar_label(bars, labels=[f"{value:.1%}" for value in ordered["subscription_rate"]],
                   padding=5)
    axis.set_xlim(0, min(1.1, max(0.15, ordered["subscription_rate"].max() * 1.27)))
    axis.xaxis.set_major_formatter(PercentFormatter(1))
    axis.set(xlabel="Subscription rate", ylabel=column,
             title=f"Subscription by {column} — training only (n={row_count:,})")
    axis.spines[["top", "right"]].set_visible(False)
    _save_figure(figure, path)


def _plot_distribution(training, column, path):
    observed = training[column].dropna().to_numpy(dtype=float)
    if column == "age":
        lower = 5 * np.floor(observed.min() / 5)
        upper = 5 * np.ceil(observed.max() / 5)
        bins = np.arange(lower, upper + 5, 5)
        xlabel = "Age (years); 5-year bins"
    else:
        # Shared bins widen in the tails, retaining every negative and large balance.
        low, high = observed.min(), observed.max()
        if low == high:
            low, high = low - 1, high + 1
        bins = 1000 * np.sinh(np.linspace(np.arcsinh(low / 1000),
                                        np.arcsinh(high / 1000), 36))
        bins[0], bins[-1] = low, high
        xlabel = "Average yearly balance (€); symmetric-log scale, linear within ±€1,000"
    figure, axis = plt.subplots(figsize=(9, 4.8), layout="constrained")
    for outcome in ("no", "yes"):
        values = training.loc[training["y"].eq(outcome), column].dropna().to_numpy(dtype=float)
        if len(values):
            axis.hist(values, bins=bins, weights=np.full(len(values), 1 / len(values)),
                      histtype="step", linewidth=2, color=OUTCOME_COLORS[outcome],
                      label=f"{outcome} (n={len(values):,})")
    if column == "balance":
        axis.set_xscale("symlog", linthresh=1000)
        ticks = [-1000, 0, 1000, 10000, 40000]
        axis.set_xticks(ticks, labels=[f"{value:,}" for value in ticks])
        axis.set_xlim(bins[0], bins[-1])
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    title = f"{column.capitalize()} by subscription — training only (n={len(training):,})"
    if column == "balance":
        title += "\nUnequal-width bins; all observed balances retained"
    axis.set(xlabel=xlabel, ylabel="Share of each outcome group per bin",
             title=title)
    axis.legend(title="Subscription", frameon=False)
    axis.spines[["top", "right"]].set_visible(False)
    _save_figure(figure, path)


def save_training_eda(training, output_dir):
    """Write supporting CSV tables and five figures for supplied training rows."""
    tables = summarize_training(training)
    output_dir = Path(output_dir)
    table_dir, figure_dir = output_dir / "tables", output_dir / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(table_dir / f"eda_{name}.csv", index=False)
    with plt.rc_context({"font.size": 11, "axes.titlepad": 14}):
        _plot_target(tables["target_counts"], len(training), figure_dir / "eda_target_counts.png")
        for column in ("job", "poutcome"):
            name = f"subscription_by_{column}"
            _plot_rates(tables[name], column, len(training), figure_dir / f"eda_{name}.png")
        for column in ("age", "balance"):
            _plot_distribution(training, column, figure_dir / f"eda_{column}_by_outcome.png")
    return tables
