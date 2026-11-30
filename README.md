# The Loss Functions: Bank Marketing

NYU DS-GA 1007 final project: how do profile and previous-campaign information
relate to term-deposit subscription, and can ranking concentrate subscribers
within a limited marketing contact budget?

Start with the executed [presentation notebook](notebooks/bank_marketing_analysis.ipynb)
or the [offline HTML presentation](outputs/reports/bank_marketing_presentation.html).
The [presentation outline and Q&A](docs/presentation_outline.md) supports rehearsal;
the [submission checklist](docs/submission_checklist.md) tracks remaining team
confirmations. Course submission has **not** been confirmed.

## Submission package

The confirmed assignment is **“Project: Code (final) and presentation.”** Final
code and a presentation are required; a report and annexes are optional. One
designated member submits one project for the entire group. Every uploaded
filename must include the group name, **The Loss Functions**.

The explicit deadline is **December 1, 2026, at 7:00 p.m. Eastern**. The platform
name and accepted file extensions remain unconfirmed.

Prepared upload filenames in a separate sibling folder, `../bank-marketing-submission/`:

- `The_Loss_Functions_Code.zip`: a `git archive` of the final clean commit,
  containing tracked project files under `The_Loss_Functions/`, without Git
  history, local environments, caches, or incidental files.
- `The_Loss_Functions_Presentation.ipynb`: an exact copy of the canonical
  executed notebook; its repository filename stays unchanged.
- `The_Loss_Functions_Presentation.html`: an exact copy of the canonical HTML;
  its repository filename stays unchanged.

These are the prepared package formats, not a claim that the platform accepts
particular extensions. Verify the upload controls before submitting.

The standalone notebook is an executed presentation copy. To rerun it, extract
the code ZIP and follow its README using the notebook inside the extracted
project. The HTML presentation can be viewed directly without running Python.

The [submission checklist](docs/submission_checklist.md) leaves the uploader,
roster, presentation slot, rehearsal, and submission receipt unconfirmed. Local
packaging and GitHub publication do not constitute course submission.

## Main findings

- Training records with a successful previous campaign outcome have a 65.66%
  subscription rate (65/99), compared with 9.09% for `unknown` outcome
  (268/2,947). These are associations with uneven group sizes, not causal effects.
- Training-only five-fold CV selected random forest by mean average precision
  (AP). Its held-out AP is **0.342238** and ROC-AUC **0.698322**. At the frozen
  `p_yes >= 0.5` threshold, precision is **72.22%** but recall is only **12.50%**;
  logistic regression and decision tree have higher recall and F1 at that threshold.
- Ranking the top **181 of 905** test records captures **51 of 104** subscribers:
  **49.04% capture**, **28.18% precision**, and **2.4519x lift**. Analytical random
  contact expects **20.8** subscribers, 20% capture, and lift 1. The constant-prior
  model's observed count of 24 instead comes from source-ID ordering of tied scores.

Ranking lift measures concentration of observed subscribers, not causal campaign
uplift or revenue. This historical random split does not establish future-campaign
performance. The model, features, threshold, budget, and tie rule stayed frozen
after CV selection; test results did not trigger a new search or calibration.

## Repository guide

| Path | Purpose |
| --- | --- |
| `bank_marketing/` | Reusable loading, EDA, preprocessing, modeling, and evaluation functions |
| `run_analysis.py` | CLI for rebuilding the four analysis stages |
| `data/` | Original CSV and dictionary, provenance, and saved source-row split |
| `outputs/tables/`, `outputs/figures/` | Published analytical results and scientific figures |
| `outputs/*.json` | Audit, CV folds, frozen configurations, and evaluation provenance |
| `notebooks/`, `outputs/reports/` | Executed presentation notebook and embedded-figure HTML |
| `docs/` | Scientific notes, presentation outline, and submission checklist |
| `tests/` | Focused checks with explicitly synthetic fixtures |
| `references/` | Original proposal and course guideline |

Detailed notes: [data and citations](data/README.md), [training EDA](docs/eda_notes.md),
[CV/model selection](docs/modeling_notes.md), and [held-out evaluation](docs/evaluation_notes.md).
The modeling notes preserve the training-stage context; evaluation notes contain
the later held-out assessment.

## Analysis setup and tests

From the repository root, use a compatible Python environment and the pinned core
dependencies (NumPy 2.1.3, pandas 2.2.3, scikit-learn 1.6.1, matplotlib 3.10.0):

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

The existing analysis environment uses Python 3.13.5. All **77 tests passed**.
If Anaconda crashes in `readline` while pytest imports `pdb`, use the documented
fallback:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -p no:debugging -q
```

## View or execute the final presentation

Open the HTML file directly in a browser for an offline presentation with embedded
figures. Open the executed notebook in Jupyter or a notebook-capable editor to
read its code and saved outputs. Six main sections form the presentation; the
appendix contains complete tables, extra figures, configurations, and citations.

Run All validates and reads published results. It demonstrates existing data,
metric, and ranking functions without refitting models, launching CV, or replacing
analytical artifacts. Root discovery uses ordinary project files, so a downloaded
repository ZIP also works without `.git`.

For fresh-kernel execution, create an isolated notebook environment with a working
CPython interpreter (the build uses **CPython 3.12.14**). This avoids the local
Anaconda/IPython `readline` startup issue while keeping the core dependency pins:

```bash
python3 -m venv .venv-notebook
.venv-notebook/bin/python -m pip install -r requirements-notebook.txt
.venv-notebook/bin/python -m ipykernel install --prefix .venv-notebook \
  --name bank-marketing --display-name "Bank Marketing"
.venv-notebook/bin/python -m nbconvert --execute --to notebook --inplace \
  --ExecutePreprocessor.kernel_name=bank-marketing \
  --ExecutePreprocessor.timeout=180 notebooks/bank_marketing_analysis.ipynb
.venv-notebook/bin/python scripts/export_presentation.py
```

Notebook tooling is pinned in `requirements-notebook.txt`. The export helper
creates `outputs/reports/bank_marketing_presentation.html` from the executed
notebook, with embedded figures and expandable supporting code. It does not
rebuild the analysis. Both local environments and notebook checkpoints are ignored
by Git.

## Rebuild the analysis deliberately

The presentation already includes validated saved results. These separate commands
regenerate analytical artifacts; `train` runs the fixed search and `evaluate`
refits the frozen family winners. They are **not** part of notebook Run All:

```bash
.venv/bin/python run_analysis.py --stage prepare
.venv/bin/python run_analysis.py --stage explore
.venv/bin/python run_analysis.py --stage train
.venv/bin/python run_analysis.py --stage evaluate
```

The source is the original UCI `bank.csv` with 4,521 records, split into 3,616
training and 905 test records using saved source-row IDs and seed 42. IDs identify
records, not established unique customers. The exact eleven-predictor allowlist
keeps the target, identifiers, and excluded current-contact fields out of model
inputs. Medians, scaling, and category vocabulary learn only within training folds.
Literal `unknown`, genuine missing values, `pdays=-1`, and valid negative balances
retain their distinct meanings.

Preparation and later stages validate source/split integrity. Evaluation verifies
the frozen configurations and reviewed module hashes before fitting. AP is not
accuracy or trapezoidal PR-AUC; CV standard deviations show fold variation, not
confidence intervals. Re-read saved probabilities with
`pandas.read_csv(..., float_precision="round_trip")`. Small cross-environment
floating-point differences should be assessed separately from displayed metrics,
classification decisions, ranks, and selected records.
