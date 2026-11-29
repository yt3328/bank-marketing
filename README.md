# The Loss Functions: Bank Marketing

NYU DS-GA 1007 final project: predict term-deposit subscriptions and examine
whether ranking records can prioritize a limited marketing contact budget.

Phase 1 is complete: original-data validation, a data-quality audit, an explicit
eleven-predictor allowlist, and a saved stratified training/test split.
Preprocessing, training-set EDA, and modeling are future work.

## Setup and preparation

From the project root, with Python 3.13 available:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_analysis.py --stage prepare
```

The supplied `data/raw/bank.csv` is the unchanged original UCI file. See
[data/README.md](data/README.md) for provenance, parsing rules, and findings.
Preparation validates an existing split before reusing it; a checksum mismatch
fails instead of overwriting the split. Only `prepare` is implemented.

This workspace was verified using Python 3.13.5, pandas 2.2.3, NumPy 2.1.3,
scikit-learn 1.6.1, and pytest 8.3.4. Its local environment was created with
`/opt/anaconda3/bin/python -m venv --system-site-packages .venv` to reuse already
installed packages; no package installation was needed. The setup above creates
an isolated environment for another machine. Full runtime versions are recorded
in `outputs/data_audit.json`.

## Checks

```bash
python -m pytest tests/test_data.py -q
python run_analysis.py --stage prepare
```

All 16 tests passed. If an Anaconda environment crashes in `readline` when
pytest imports `pdb` before tests run, use this optional fallback:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -p no:debugging tests/test_data.py -q
```

This disables inherited third-party plugins and pytest's debugging plugin while
keeping the data tests enabled. Test fixtures in `tests/fixtures/` are explicitly
synthetic and are separate from project data.

Preparation was run twice; both runs succeeded and the saved split stayed
byte-for-byte identical. No rows were removed or imputed, and no model was fit.

## Files and outputs

- `bank_marketing/data.py`: loading, validation, target encoding, predictor
  selection, audit, and checksum-checked split persistence.
- `run_analysis.py`: preparation entry point.
- `data/raw/`: unchanged CSV and accompanying original data dictionary.
- `data/provenance.json`: source, retrieval time, archive members, and checksums.
- `data/split_indices.json`: source row identifiers, seed, method, and class counts.
- `outputs/data_audit.json`: observed schema, types, quality counts, numeric
  summaries, proposal-count comparison, provenance, and runtime versions.
- `outputs/tables/data_quality.csv`: one quality-summary row per source column.
- `tests/`: focused checks and clearly labeled small fixtures.
- `requirements.txt` and `.gitignore`: minimal dependency setup and local-file exclusions.

Next: implement leakage-safe preprocessing and training-set EDA using the saved
training identifiers. Keep the test partition reserved for final evaluation.
