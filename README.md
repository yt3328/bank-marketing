# The Loss Functions: Bank Marketing

**[Final PowerPoint presentation](presentation/The_Loss_Functions_Presentation.pptx)**

NYU DS-GA 1007 final project: examine relationships between profile and previous
campaign information and term-deposit subscription, compare classifiers fairly,
and test whether ranking concentrates subscribers within a 20% contact budget.

## Main findings

- In the training partition, previous campaign success has 65 subscribers among
  99 records (65.66%), versus 268 among 2,947 records with `unknown` previous
  outcome (9.09%). Student records have 17/65 subscribers (26.15%), compared with
  55/773 blue-collar records (7.12%). These are unadjusted associations with
  uneven group sizes. Both outcome groups have median age 39; median balances
  are EUR 674 for subscribers and EUR 427 for non-subscribers.
- Training-only cross-validation selected random forest by mean average precision
  (AP). Its top **181 of 905** test records contain **51 of 104** subscribers:
  **49.04% capture**, **28.18% precision**, and **2.4519x lift**.
- At the fixed `p_yes >= 0.5` threshold, forest precision is **72.22%**, but recall
  is only **12.50%**: TN/FP/FN/TP are **796/5/91/13**. Logistic regression and
  decision tree have higher recall and F1 at that threshold. Random forest
  remains the model selected before test evaluation.

Held-out metrics for the four frozen family winners:

| Model | AP | ROC-AUC | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Constant-prior baseline | 0.1149 | 0.5000 | 0.0000 | 0.0000 | 0.0000 |
| Logistic regression | 0.3058 | 0.6832 | 0.5926 | 0.1538 | 0.2443 |
| Decision tree | 0.2777 | 0.6303 | 0.5806 | 0.1731 | 0.2667 |
| Random forest | 0.3422 | 0.6983 | 0.7222 | 0.1250 | 0.2131 |

See the [training EDA tables](outputs/tables/eda_subscription_by_poutcome.csv),
[job rates](outputs/tables/eda_subscription_by_job.csv),
[complete test metrics](outputs/tables/test_metrics.csv), and
[contact-budget results](outputs/tables/top20_results.csv).

Ranking lift describes concentration of observed subscribers, not causal campaign
uplift or revenue. Records do not establish unique customer identities. A random
split of this historical sample does not establish future-campaign performance.
Small groups and overlapping distributions limit interpretation of profile rates.

## Repository guide

| Path | Purpose |
| --- | --- |
| `presentation/` | Final editable PowerPoint |
| `bank_marketing/` | Reusable loading, EDA, preprocessing, modeling, and evaluation functions |
| `run_analysis.py` | CLI coordinating the four analysis stages |
| `requirements.txt` | Tested core dependency versions |
| `data/` | Original CSV/dictionary, provenance, and persistent source-row split |
| `outputs/tables/`, `outputs/figures/` | Published scientific results and figures |
| `outputs/*.json` | Audit, preprocessing diagnostics, CV folds, frozen configurations, and evaluation provenance |
| `tests/` | Focused checks and explicitly synthetic fixtures |

## Setup and tests

The analysis was tested with Python 3.13.5, NumPy 2.1.3, pandas 2.2.3,
scikit-learn 1.6.1, matplotlib 3.10.0, and pytest 8.3.4. From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

The suite contains 77 tests. If Anaconda crashes in `readline` while pytest
imports `pdb`, use the existing fallback:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -p no:debugging -q
```

The Git executable is currently required for the full `train` rebuild and full
suite: training collects optional starting-commit metadata, and a training-stage
test exercises that call. A missing `.git` directory is handled; a missing Git
executable is not. Git history is unnecessary in an extracted code package.
Frozen evaluation itself needs only Python and the installed packages.
The [fixture README](tests/fixtures/README.md) identifies invented test records.

## Quick frozen evaluation

```bash
python run_analysis.py --stage evaluate
```

This reconstructs all four family winners from complete saved parameters in
[model_selection.json](outputs/model_selection.json), fits each fresh complete
pipeline on the saved training rows, and evaluates the saved test rows. It does
not search parameters, calibrate probabilities, optimize thresholds, or change
model selection. It validates source/split checksums, the predictor policy,
configurations, rules, and reviewed module hashes before fitting or replacing
outputs. [Evaluation provenance](outputs/evaluation_summary.json) records the
applied rules, partition counts, runtime versions, and executed-source hashes.

## Reproduce the full analysis deliberately

These commands regenerate analytical outputs; `train` runs the fixed CV search:

```bash
python run_analysis.py --stage prepare
python run_analysis.py --stage explore
python run_analysis.py --stage train
python run_analysis.py --stage evaluate
```

### Data and preprocessing contract

The original UCI `bank.csv` has 4,521 records: 521 subscribers and 4,000
non-subscribers. The saved stratified 80/20 split uses seed 42: 3,616 training
records (417 subscribers) and 905 test records (104 subscribers). Source-row IDs
are assigned before splitting and remain separate from predictors and target.

The exact eleven original predictors are:

```text
age, job, marital, education, balance, default, housing, loan, pdays, previous, poutcome
```

`contact`, `day`, `month`, `duration`, and `campaign` are excluded. Duration is
unsuitable for prediction before a call finishes; excluding the other
current-contact fields is the project's input policy. The target is yes=1/no=0.
Raw data stays unchanged. Literal `unknown` differs from an empty value, and
negative balances are valid. Matching predictor profiles do not prove duplicate
customers. [Data documentation](data/README.md) records parsing and audit details.

Preprocessing replaces `pdays=-1` with missing numeric days before median
imputation. Two indicators distinguish no prior contact `(0,0)`, recorded contact
`(1,0)`, and genuinely missing history `(0,1)`. Numeric medians learn during fit;
an entirely missing fit column is retained with the explicit zero fallback.
Logistic regression scales numeric values; trees leave them unscaled. History
indicators are unscaled. Genuine categorical missingness uses `__missing__`, while
`unknown` stays observed. One-hot encoding learns fit-only vocabulary and ignores
unseen transform categories. Original inputs can expand to more columns.

### Shared comparison and frozen evaluation rules

One materialized five-fold stratified split, shuffled with seed 42, is shared by
all candidates. Each complete pipeline learns medians, scaling, and vocabulary
inside its fitting fold. No full-training preview matrix is reused for CV.
[Saved folds](outputs/cv_folds.json) use original source-row identifiers.

The fixed grids contain six logistic, twelve decision-tree, and eight forest
configurations plus a constant-prior baseline: 135 validation fits and four
family-winner refits. Selection uses highest unrounded mean validation AP;
ROC-AUC is secondary. Exact ties choose the first fixed-grid candidate, then
baseline, logistic regression, decision tree, and random forest across families.
[Candidate results](outputs/tables/cv_results.csv) and the
[family comparison](outputs/tables/model_comparison.csv) retain all scores.
AP is neither accuracy nor trapezoidal PR-AUC. Fold standard deviations describe
variation, not confidence intervals. CV also guided tuning, so its results are
distinct from the final held-out assessment.

The frozen forest uses 200 trees, `max_features="sqrt"`, `max_depth=None`,
`min_samples_leaf=10`, `class_weight=None`, seed 42, and unscaled numeric inputs.
The complete saved dictionaries remain the reconstruction source of truth.
Positive probabilities locate encoded class 1 explicitly. Classification uses
`p_yes >= 0.5`, with confusion labels `[0,1]` and `zero_division=0`. AP, ROC-AUC,
and their curves use original probability scores without jitter or unique ranks.

Budget ranking is separate from classification: sort probability descending,
then source-row ID ascending for exact ties; select `ceil(0.2*n)` records.
Precision is selected subscribers divided by k, capture divides by all test
subscribers, and lift is capture divided by actual `k/n`. Analytical random
contact expects 20.8 subscribers, 20% capture, 11.49% precision, and lift 1 for
181 contacts. The constant-prior model's observed 24 subscribers instead come
from deterministic ordering of its tied scores. No test-driven reselection occurs.
Read [saved predictions](outputs/tables/test_predictions.csv) with
`pandas.read_csv(..., float_precision="round_trip")` to preserve probability ties
and threshold decisions. Small cross-environment numerical differences should be
compared separately from classifications, ranks, and selected records.

## Dataset credit and license

Source: [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing).
Moro, S., Rita, P., and Cortez, P. (2014), *Bank Marketing*, UCI Machine Learning
Repository, [doi:10.24432/C5K306](https://doi.org/10.24432/C5K306), licensed CC BY 4.0.
The original dictionary requests Moro, S., Laureano, R., and Cortez, P. (2011),
*Using Data Mining for Bank Direct Marketing: An Application of the CRISP-DM
Methodology*, Proceedings of ESM'2011, pp. 117–121.
[Paper](http://hdl.handle.net/1822/14838). Source/archive information and checksums
are retained in [data provenance](data/provenance.json) and the original dictionary.
