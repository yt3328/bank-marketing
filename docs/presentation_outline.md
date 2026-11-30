# Presentation outline and Q&A

The Loss Functions asks whether profile and previous-campaign information can
help prioritize a limited term-deposit contact budget. The main notebook has six
sections; keep complete tables, configuration details, and secondary figures in
the appendix for questions.

## Main narrative

| Section | Point to communicate | Evidence or Python demonstration |
| --- | --- | --- |
| A. Research questions and setting | Which associations appear, how do classifiers compare, and does ranking concentrate subscribers? | A bank has a limited contact budget; the outcome is subscription. Describe records rather than assuming unique customers. |
| B. Data and Python preparation | A reproducible input contract precedes the analysis. | Original UCI `bank.csv`; 4,521 records; saved 3,616/905 split; loader/schema validation, explicit predictor selection, encoded target, and checksum checks. |
| C. Training-only exploration | Job and previous campaign outcome show associations, with uneven group sizes. | Previous success: 65/99 subscribers; unknown outcome: 268/2,947. Students: 17/65; blue-collar: 55/773. Explain pandas grouping and aggregation; use age/balance summaries briefly. |
| D. Fair model comparison | Every candidate gets the same folds, with preprocessing learned inside each fitting fold. | Reusable factory functions, complete pipelines, shared five-fold CV, and AP selection. Random forest mean CV AP is 0.339589; fold standard deviation 0.050155 is variation, not a confidence interval. |
| E. Held-out evaluation and budget ranking | Threshold classification and the 20% budget answer different questions. | Random forest: 13/104 subscribers found at 0.5, but 51/104 captured among the top 181 records; show gains centrally and the confusion matrix. Keep all four models in the comparison. |
| F. Conclusions and limitations | Ranking concentrates observed subscribers, with clear limits. | Capture 49.04%, precision 28.18%, lift 2.4519. Explain low threshold recall, observational outcomes, historical/random-split limits, and reproducibility without a new search. |

The course assesses Python understanding, program quality, data manipulation and
insights, and presentation at 20% each; visualizations and originality contribute
10% each. Modeling itself is not graded. Explain the code choices rather than
spending the presentation on estimator theory.

## Proposed speaker slots and timing

Names and group size are **unconfirmed**. These are proposed speaking assignments,
not claims about completed teammate contributions. Choose one variant after the
roster is confirmed. Every slot includes at least two minutes of speaking;
rehearse transitions within the total limit. Appendix discussion belongs in Q&A.

| Confirmed group size | Proposed unassigned slots | Target speaking total | Buffer within course limit |
| --- | --- | ---: | ---: |
| Two | Slot A: sections A-C, 2:40. Slot B: sections D-F, 3:00. | 5:40 | 0:20 before the 6-minute maximum |
| Three | Slot A: sections A-B, 2:10. Slot B: sections C-D, 2:40. Slot C: sections E-F, 2:40. | 7:30 | 0:30 before the 8-minute maximum |
| Four | Slot A: sections A-B, 2:10. Slot B: section C, 2:10. Slot C: section D, 2:10. Slot D: sections E-F, 3:00. | 9:30 | 0:30 before the 10-minute maximum |

Allow up to ten additional minutes for panel questions. Do not count possible
Q&A time toward anyone's minimum two-minute presentation contribution.

## Likely questions and concise answers

**Why exclude duration?** It records the completed call's length and is unsuitable
for a prediction made before that call finishes. Excluding `contact`, `day`,
`month`, and `campaign` is the project's chosen current-contact input policy; we
do not claim those fields all become available at the same instant.

**Why fit preprocessing inside CV folds?** Medians, scaling statistics, and
category vocabulary must be learned only from that fold's fitting rows. A single
preprocessed full-training matrix would let validation information influence
those learned values. Each complete pipeline is cloned and fitted per fold.

**Why select by AP?** Subscription is uncommon, and AP summarizes precision and
recall across probability thresholds. Majority-label accuracy can obscure this
imbalance. AP is not accuracy or trapezoidal PR-AUC; ROC-AUC is secondary. CV
scores guided tuning, while the saved test results provide the held-out check.

**How are `pdays = -1` and `unknown` handled?** The raw data stays unchanged.
Derived numeric days become missing for -1 before training-fit median imputation.
Two indicators distinguish no prior contact, recorded contact, and genuinely
missing history. Literal `unknown` remains a category; real categorical missing
values use `__missing__`. One-hot encoding ignores unseen transform categories.

**Why low random-forest recall but useful budget capture?** The fixed threshold
labels only 18 records positive, including 13 subscribers: recall is 12.50%.
Selecting the top 181 scores instead captures 51 subscribers, or 49.04%. Those
are different decision rules. Logistic regression and decision tree have higher
recall and F1 at 0.5; random forest is not best on every metric.

**What does 2.45x lift mean?** The top 20% contains 49.04% of observed subscribers:
0.4904 / 0.20 is approximately 2.45. It measures subscriber concentration relative
to random-contact expectation, not causal campaign uplift or revenue.

**Why does the constant-prior ranking capture 24 rather than the random expectation
of 20.8 subscribers?** All its probability scores tie, so the frozen ordering
uses source-row ID ascending. That is a deterministic observed selection. The
analytical random reference instead has expected capture 20%, expected precision
11.49%, expected lift 1, and a possibly fractional expected count of 20.8.

**Did test results change the chosen model?** No. Training-only mean CV AP selected
random forest before test evaluation. The frozen model, features, 0.5 threshold,
20% budget, and tie rule were retained; no test-driven search or calibration ran.

**Which Python work should each presenter understand?** Everyone should be able
to trace source records through validation, saved row IDs, raw predictors,
fold-specific preprocessing, and saved probabilities. Each proposed slot should
also prepare the following details:

| Proposed topic responsibility | Functions and decisions to explain |
| --- | --- |
| Data and input contract | `load_bank_data`, `encode_target`, `select_predictors`, `file_sha256`, `validate_split`; exceptions, pandas dtypes, sentinel/category distinctions, and source IDs as record positions. |
| Exploration | `summarize_training`; pandas `groupby`/aggregation, counts and denominators, training-only selection, and histogram scales. |
| Comparison | `build_preprocessor`, `build_model_pipeline`, `make_cv_folds`, `select_winners`; functions returning fresh objects, pipelines, materialized fold arrays, deterministic ties, and modular CLI stages. |
| Evaluation and ranking | `positive_class_probability`, `classification_metrics`, `rank_predictions`, `ranking_metrics`, `analytical_random_reference`; explicit class lookup, vectorized thresholding, stable multi-column sorting, and actual `k/n` arithmetic. |

**Can the findings be used for a future campaign?** This historical random split
does not establish future performance, causal response to contact, or profit.
Future work could examine temporal/external validation and an appropriately
designed campaign study. Those experiments are not part of this submission.

## Sources and preparation links

- [Course guideline](../references/Project_DSGA1007_Fall2026.pdf), especially pages
  1 and 3, supplies the assessment and timing requirements.
- [Original proposal](../references/The_Loss_Functions_Bank_Proposal%202.pdf)
  supplies planning context and group name. Its earlier correlation values are
  not presented as verified current findings.
- [EDA notes](eda_notes.md), [modeling notes](modeling_notes.md), and
  [evaluation notes](evaluation_notes.md) explain the saved scientific evidence.
- [Submission checklist](submission_checklist.md) records the remaining team
  confirmations. Assign actual names only after the roster is confirmed.
