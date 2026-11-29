# Training-only model comparison

This run used only the 3,616 saved training records: 417 subscribers and 3,199
non-subscribers. Every candidate received the same five materialized stratified
folds, shuffled with random_state=42. Each complete pipeline learned imputation,
scaling where applicable, and categorical vocabulary within its fitting fold.
Held-out test records were used only for existing source/split integrity checks;
no held-out predictions or evaluation were performed.

## Actual cross-validation results

Values below are means +/- population standard deviations across five validation
folds. The standard deviation describes fold-to-fold variation, not a confidence
interval. AP means scikit-learn average precision, not trapezoidal PR-AUC.

| Family winner | Average precision (AP) | ROC-AUC |
| --- | ---: | ---: |
| Majority-label / constant-prior baseline | 0.115321 +/- 0.000640 | 0.500000 +/- 0.000000 |
| Logistic regression | 0.314671 +/- 0.045508 | 0.678736 +/- 0.026808 |
| Decision tree | 0.271370 +/- 0.042942 | 0.647386 +/- 0.038593 |
| Random forest | 0.339589 +/- 0.050155 | 0.689930 +/- 0.035944 |

The run completed the fixed 27 candidates (one baseline, six logistic, twelve
tree, eight forest), totaling 135 validation fits and four full-training
family-winner refits. All candidate fold scores, means, and standard deviations
are finite. [Candidate results](../outputs/tables/cv_results.csv) include every
configuration and individual fold score; [family comparison](../outputs/tables/model_comparison.csv)
contains the four winners.

## Selection and frozen configurations

**Random forest is both the overall selection and the best learned model**, with
the highest unrounded mean validation AP, 0.3395890923857574. Its numeric
preprocessing is unscaled. The frozen settings are 200 trees,
max_features="sqrt", max_depth=None, min_samples_leaf=10, class_weight=None,
random_state=42, and n_jobs=1. Remaining estimator settings are recorded in
[model_selection.json](../outputs/model_selection.json).

The logistic winner uses C=1.0 and class_weight=None, with scaled numeric inputs,
solver="liblinear", L2 penalty, max_iter=2000, and random_state=42. The decision
tree winner uses max_depth=None, min_samples_leaf=20, class_weight=None, and
random_state=42. The baseline uses DummyClassifier(strategy="prior"), predicting
the majority label and a constant fitted class prior.

The forest's mean AP exceeds logistic regression by about 0.0249; this comparison
does not establish a statistically significant or final held-out advantage.
Decision tree performs worse than logistic regression on both mean validation
metrics despite its flexibility. The baseline has ROC-AUC 0.5, while its AP is
the validation subscriber prevalence in each fold.

Selection uses unrounded mean AP. Exact within-family ties choose the first
candidate in the fixed grid order. Exact across-family ties prefer baseline,
logistic regression, decision tree, then random forest; the baseline is eligible
to win. ROC-AUC does not override AP selection.

## Reproducibility and limits

[Saved folds](../outputs/cv_folds.json) use original source-row identifiers.
Their fitting/validation sets are disjoint, cover the saved training partition,
contain both classes, and exclude all held-out test identifiers. Each training
identifier appears in validation exactly once.

Selection metadata contains all family-winner estimator settings, preprocessing
variants, seeds, runtime versions, source/split checksums, and source-file
checksums. The starting Git HEAD is context only: the implementation was
uncommitted during execution, so the checksums identify the actual source used.
No fitted model objects are serialized.

These scores also guided parameter tuning and family selection, so they can be
optimistic for the selected configuration. They are not independent final
evaluation results. Fold variation is substantial relative to the difference
between the forest and logistic means; final evaluation is still pending.

No solver convergence warning or failed fit occurred, and no numerical adjustment
was needed. The local sandbox emitted CPU-cache query notices and a Matplotlib
cache-directory fallback notice; the comparison and figure generation completed.
Execution was serial, with random forest n_jobs=1, avoiding nested parallelism.

The raw CSV, dictionary, provenance, saved train/test split, and prior EDA outputs
remain unchanged. The next stage must reconstruct and refit frozen configurations
on all saved training rows without another search. Frozen evaluation rules are:
positive class yes=1; positive classification when p_yes >= 0.5; ranking fraction
20%; select ceil(0.2 * n) records; descending probability with source-row identifier
ascending for score ties; no threshold optimization. These rules have not yet
been applied to the held-out test partition, and no customer-ranking results are
reported here.
