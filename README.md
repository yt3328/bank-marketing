# The Loss Functions: Bank Marketing

NYU DS-GA 1007 final project: predict term-deposit subscriptions and examine
whether ranking records can prioritize a limited marketing contact budget.

Phases 1 and 2 are complete: original-data validation, a checksum-protected
training/test split, training-set exploration, and reusable preprocessing.
Classifier training and evaluation are the following stage.

## Setup and preparation

From the project root, with Python 3.13 available:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_analysis.py --stage prepare
python run_analysis.py --stage explore
```

The supplied `data/raw/bank.csv` is the unchanged original UCI file. See
[data/README.md](data/README.md) for provenance, parsing rules, and findings.
Preparation validates an existing split before reusing it; a checksum mismatch
fails instead of overwriting the split. Exploration requires that saved split
and validates it before writing outputs. It never creates a replacement split.

All new EDA summaries and preprocessing preview fits use only the **3,616 saved
training rows**. Full-source checks verify data and partition integrity; the
905 test rows remain reserved for final evaluation.

This workspace was verified using Python 3.13.5, pandas 2.2.3, NumPy 2.1.3,
scikit-learn 1.6.1, matplotlib 3.10.0, and pytest 8.3.4. Its local environment was
created with
`/opt/anaconda3/bin/python -m venv --system-site-packages .venv` to reuse already
installed packages; no package installation was needed. The setup above creates
an isolated environment for another machine. Runtime versions are recorded in
`outputs/data_audit.json` and `outputs/preprocessing_summary.json`.

## Checks

```bash
python -m pytest -q
python run_analysis.py --stage prepare
python run_analysis.py --stage explore
```

All 30 tests passed. If an Anaconda environment crashes in `readline` when
pytest imports `pdb` before tests run, use this optional fallback:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -p no:debugging -q
```

This disables inherited third-party plugins and pytest's debugging plugin while
keeping the data tests enabled. Test fixtures in `tests/fixtures/` are explicitly
synthetic and are separate from project data.

The checks cover nullable values, unseen categories, row order, input immutability,
unchanged fitted statistics during validation transforms, and training-only
partition use. Raw CSV, dictionary, provenance, and saved split bytes remain
unchanged. No classifier has been fitted.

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

Future cross-validation must receive raw training predictors and fit a fresh
preprocessor **inside each model pipeline and training fold**. Never preprocess
the complete training partition once and cross-validate that transformed matrix.

## Files and outputs

- `bank_marketing/data.py`: loading, validation, target encoding, predictor
  selection, audit, and checksum-checked split persistence.
- `bank_marketing/eda.py`: training summaries and figures.
- `bank_marketing/preprocessing.py`: fresh scaled/unscaled preprocessing factories.
- `run_analysis.py`: preparation and exploration entry point.
- `data/raw/`: unchanged CSV and accompanying original data dictionary.
- `data/provenance.json`: source, retrieval time, archive members, and checksums.
- `data/split_indices.json`: source row identifiers, seed, method, and class counts.
- `outputs/data_audit.json`: observed schema, types, quality counts, numeric
  summaries, proposal-count comparison, provenance, and runtime versions.
- `outputs/tables/data_quality.csv`: one quality-summary row per source column.
- `outputs/tables/eda_*.csv` and `outputs/figures/eda_*.png`: training EDA outputs.
- `outputs/preprocessing_summary.json`: training-only diagnostic previews.
- `docs/eda_notes.md`: observations supported by generated training tables.
- `tests/`: focused checks and clearly labeled small fixtures.
- `requirements.txt` and `.gitignore`: minimal dependency setup and local-file exclusions.

Next: classifier training with preprocessing fitted within training folds. Keep
the test partition reserved for final evaluation.
