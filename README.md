# The Loss Functions: Bank Marketing

NYU DS-GA 1007 final project: predict term-deposit subscriptions and examine
whether ranking records can prioritize a limited marketing contact budget.

Phases 1 through 4 cover original-data validation, a checksum-protected
training/test split, training-set exploration, reusable preprocessing, and
training-only model comparison and selection, and final held-out evaluation and
customer ranking. The presentation-ready notebook and submission preparation
are the following stage.

## Setup and preparation

From the project root, with Python 3.13 available:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_analysis.py --stage prepare
python run_analysis.py --stage explore
python run_analysis.py --stage train
python run_analysis.py --stage evaluate
```

The supplied `data/raw/bank.csv` is the unchanged original UCI file. See
[data/README.md](data/README.md) for provenance, parsing rules, and findings.
Preparation validates an existing split before reusing it; a checksum mismatch
fails instead of overwriting the split. Exploration and training require that
saved split and validate it before writing outputs. Neither creates a replacement
split. Evaluation also requires the frozen model-selection file and verifies its
source/split checksums, family configurations, rules, and reviewed module hashes
before fitting or replacing outputs.

All EDA summaries, preprocessing fits, model tuning, and CV metrics use only the
**3,616 saved training rows**. Evaluation refits the four frozen pipelines on
those training rows, then predicts the **905 saved test rows**, containing 104
subscribers and 801 non-subscribers. No preprocessing learns from the test data.

This workspace was verified using Python 3.13.5, pandas 2.2.3, NumPy 2.1.3,
scikit-learn 1.6.1, matplotlib 3.10.0, and pytest 8.3.4. Its local environment was
created with
`/opt/anaconda3/bin/python -m venv --system-site-packages .venv` to reuse already
installed packages; no package installation was needed. The setup above creates
an isolated environment for another machine. Runtime versions are recorded in
`outputs/data_audit.json`, `outputs/preprocessing_summary.json`, and
`outputs/model_selection.json` and `outputs/evaluation_summary.json`.

## Checks

```bash
python -m pytest -q
python run_analysis.py --stage prepare
python run_analysis.py --stage explore
python run_analysis.py --stage train
python run_analysis.py --stage evaluate
```

All 77 tests passed. If an Anaconda environment crashes in `readline` when pytest imports `pdb`
before tests run, use this optional fallback:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -p no:debugging -q
```

This disables inherited third-party plugins and pytest's debugging plugin while
keeping the data tests enabled. Test fixtures in `tests/fixtures/` are explicitly
synthetic and are separate from project data.

The checks cover nullable values, unseen categories, row order, input immutability,
unchanged fitted statistics during validation transforms, training-only partition
use, CV-fold integrity, deterministic selection, model reconstruction, probability
threshold boundaries, and ranking arithmetic. Raw CSV, dictionary, provenance,
saved split, frozen model selection, CV artifacts, and prior EDA output bytes
remain unchanged.

## Training exploration

Five figures in `outputs/figures/` have matching supporting CSVs in
`outputs/tables/`, using these stems:

| Stem | Contents |
| --- | --- |
| `eda_target_counts` | Training outcome counts and percentages |
| `eda_subscription_by_job` | Job counts, subscriber counts, and subscription rates |
| `eda_subscription_by_poutcome` | Previous-outcome counts and subscription rates |
| `eda_age_by_outcome` | Age distributions and summaries by outcome |
| `eda_balance_by_outcome` | Balance distributions and summaries by outcome |

Rate charts show group sizes and preserve `unknown`. Distribution histograms show
the share of each outcome group per bin. Balance uses a symmetric-log x-axis,
linear within +/- EUR 1,000, with unequal-width bins; negative and extreme values
are retained. [EDA notes](docs/eda_notes.md) give five descriptive observations
with supporting counts and limits on interpretation.

## Preprocessing

`bank_marketing.preprocessing.build_preprocessor(scale_numeric=True)` returns a
fresh, unfitted scikit-learn Pipeline. It selects exactly the eleven original
predictors; target, excluded columns, and identifier columns cannot enter its
output. Caller-owned data and row order are preserved.

- Numeric inputs are `age`, `balance`, `pdays`, and `previous`. Medians are learned
  during each fit. Negative balances remain valid. The scaled variant applies
  StandardScaler to these four columns; `scale_numeric=False` leaves their
  imputed values unscaled for tree models.
- `pdays == -1` becomes missing in the derived numeric days feature. Two unscaled
  binary indicators represent history: `previously_contacted` is 1 for nonnegative
  pdays, and `contact_history_missing` is 1 for genuinely missing pdays. Thus no
  previous contact is `(0, 0)`, recorded contact is `(1, 0)`, and missing history
  is `(0, 1)`. Raw pdays is unchanged.
- Seven categorical predictors keep literal `unknown`. Genuine missing values
  receive `__missing__`; OneHotEncoder learns vocabulary from its fit subset and
  ignores unseen categories at transform time. Nullable pandas values are
  converted to ordinary NumPy missing values for sklearn compatibility.
- An entirely missing numeric fit column has no median; `keep_empty_features=True`
  retains it with sklearn's zero fallback. This also covers folds containing no
  recorded prior contacts; the history indicators preserve the distinction.

Eleven original predictors expand into **35 columns** in both current previews:
four numeric, 29 one-hot, and two history indicators. The training-only medians
are age 39, balance 450.5, pdays 187, and previous 0. The diagnostic
`outputs/preprocessing_summary.json` records feature names, dimensions, finite-value
checks, runtime versions, and source/split checksums. Preview matrices and fitted
objects are not saved for reuse.

Cross-validation receives raw training predictors and fits a fresh preprocessor
**inside each model pipeline and training fold**. Never preprocess the complete
training partition once and cross-validate that transformed matrix. Fold-specific
category vocabularies may produce different transformed widths; the 35-column
preview is not a fixed modeling requirement.

## Training-only model comparison

```bash
python run_analysis.py --stage train
```

One materialized `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` is
shared by every candidate. Fitting and validation folds are disjoint, each
training row appears in validation exactly once, both classes occur in each
fold, and no held-out test identifier enters CV. Saved fold assignments use the
original source-row identifiers.

| Family | Candidates | Tuned parameters |
| --- | ---: | --- |
| Majority-label / constant-prior baseline | 1 | `DummyClassifier(strategy="prior")`; no tuning |
| Logistic regression | 6 | `C=[0.1, 1.0, 10.0]`, `class_weight=[None, "balanced"]` |
| Decision tree | 12 | `max_depth=[3, 5, None]`, `min_samples_leaf=[5, 20]`, `class_weight=[None, "balanced"]` |
| Random forest | 8 | `max_depth=[5, None]`, `min_samples_leaf=[2, 10]`, `class_weight=[None, "balanced"]` |

Logistic regression uses scaled numeric inputs, `solver="liblinear"`, L2
regularization, `max_iter=2000`, and `random_state=42`. Trees use unscaled inputs
and `random_state=42`; the forest has 200 trees, `max_features="sqrt"`, and
`n_jobs=1`. Every candidate is a complete preprocessing/classifier pipeline.
The fixed search entails **135 validation fits** and **four full-training
family-winner refits**. Search errors and convergence warnings are surfaced.

GridSearchCV uses **Average precision (AP)** as the refitting and selection
metric, with ROC-AUC as a secondary metric. AP is not trapezoidal PR-AUC. Each
family's winner has the highest unrounded mean validation AP; an exact tie uses
the first candidate in the fixed grid order. Across families, exact ties prefer
baseline, logistic regression, decision tree, then random forest. The baseline
can win overall, and the best learned model is recorded separately.

Tables and the comparison figure report means and standard deviations across
the five folds. The standard deviation describes fold-to-fold variation, not a
confidence interval. These are tuning/CV comparisons; they remain distinct from
the final held-out results. [Modeling notes](docs/modeling_notes.md) discuss the
actual results and selection.

`outputs/model_selection.json` freezes all family winners, including fixed and
tuned estimator settings, preprocessing variants, seeds, selection rules,
source/split checksums, runtime versions, and executed-source checksums. Fitted
model objects are not serialized; the next stage can reconstruct and refit the
frozen configurations without another search.

The frozen final-evaluation rules specify the positive class encoded `yes=1`, classification using
`p_yes >= 0.5`, and ranking selects `ceil(0.2 * n)` records. Score ties use
source-row identifier ascending. Evaluation applies these rules without threshold
optimization or a new model search.

## Held-out evaluation and ranking

```bash
python run_analysis.py --stage evaluate
```

The command reconstructs every family winner from its complete saved estimator
parameters and preprocessing variant. Random forest remains the CV-selected
model even if an alternative has a better held-out metric. The frozen training
metadata stays unchanged; evaluation provenance records the new runner and
evaluation-module hashes separately from the three reviewed training modules.

Positive-class probabilities are located using encoded class 1 in `classes_`.
AP and ROC-AUC use the original scores, including ties. Classification explicitly
uses `p_yes >= 0.5`, with precision/recall/F1 and confusion counts at that fixed
threshold. The constant-prior baseline predicts no positives because its training
subscriber prior is below 0.5; zero-division handling returns zero precision,
recall, and F1.

Budget ranking is separate from threshold classification. Scores sort descending,
then source-row IDs ascend for exact ties. The top `ceil(0.2 * n)` records are
selected: 181 of 905 test records. Capture is selected subscribers divided by all
test subscribers; precision is selected subscribers divided by 181; lift divides
capture by the actual selected fraction `181/905`. Labels never determine
ranking membership.

The analytical random-contact reference reports expected capture `k/n`, expected
precision equal to test prevalence, expected lift 1, and expected subscriber count
`k * prevalence`. These expectations are separate from the constant-prior
classifier's observed, source-ID-tiebroken ranking.

Tables are saved under `outputs/tables/`: `test_metrics.csv`,
`test_predictions.csv`, `top20_results.csv`, and `test_gains_curve.csv`. Four
figures in `outputs/figures/` show ROC, step-rendered precision–recall, the selected
forest's confusion matrix, and cumulative gains against the random diagonal.
[Evaluation notes](docs/evaluation_notes.md) interpret the actual results and
their limits. Ranking lift describes concentration of observed subscribers,
not causal campaign uplift or revenue; this random historical split does not
establish future-campaign performance.

Prediction probabilities retain 17 significant digits. When rereading them, use
round-trip-safe parsing:

```python
import pandas

predictions = pandas.read_csv("outputs/tables/test_predictions.csv", float_precision="round_trip")
```

`outputs/evaluation_summary.json` records partition counts, source/split/frozen
selection checksums, runtime/code provenance, applied rules, and the separately
labeled analytical reference. Re-executing `evaluate` with unchanged inputs and
rules is supported; no permanent test-set lock is created.

## Files and outputs

- `bank_marketing/data.py`: loading, validation, target encoding, predictor
  selection, audit, and checksum-checked split persistence.
- `bank_marketing/eda.py`: training summaries and figures.
- `bank_marketing/preprocessing.py`: fresh scaled/unscaled preprocessing factories.
- `bank_marketing/modeling.py`: complete model pipelines, shared folds, search,
  selection, and comparison figure.
- `bank_marketing/evaluation.py`: frozen-model refits, held-out metrics, ranking,
  analytical reference, and final figures.
- `run_analysis.py`: preparation, exploration, training, and evaluation entry point.
- `data/raw/`: unchanged CSV and accompanying original data dictionary.
- `data/provenance.json`: source, retrieval time, archive members, and checksums.
- `data/split_indices.json`: source row identifiers, seed, method, and class counts.
- `outputs/data_audit.json`: observed schema, types, quality counts, numeric
  summaries, proposal-count comparison, provenance, and runtime versions.
- `outputs/tables/data_quality.csv`: one quality-summary row per source column.
- `outputs/tables/eda_*.csv` and `outputs/figures/eda_*.png`: training EDA outputs.
- `outputs/preprocessing_summary.json`: training-only diagnostic previews.
- `docs/eda_notes.md`: observations supported by generated training tables.
- `outputs/tables/cv_results.csv`: all candidates, parameters, fold scores, means,
  and standard deviations.
- `outputs/tables/model_comparison.csv`: baseline and each learned family's winner.
- `outputs/cv_folds.json`: shared fold assignments using original source-row IDs.
- `outputs/model_selection.json`: frozen configurations and evaluation rules.
- `outputs/figures/cv_model_comparison.png`: actual five-fold CV comparison.
- `docs/modeling_notes.md`: interpretation and limits of model selection.
- `outputs/tables/test_*.csv` and `outputs/tables/top20_results.csv`: final
  predictions, metrics, ranking results, and full gains curves.
- `outputs/figures/eval_*.png`: four held-out evaluation figures.
- `outputs/evaluation_summary.json`: frozen inputs, applied rules, and provenance.
- `docs/evaluation_notes.md`: held-out findings and interpretation limits.
- `tests/`: focused checks and clearly labeled small fixtures.
- `requirements.txt` and `.gitignore`: minimal dependency setup and local-file exclusions.

Next: prepare the presentation-ready notebook and final submission using these
verified artifacts. Preserve the frozen model choice and evaluation rules.
