# Final held-out evaluation and ranking

The four complete pipelines were reconstructed from the frozen Phase 3 family
configurations and fitted on the saved 3,616 training records (417 subscribers,
3,199 non-subscribers). Evaluation uses exactly the 905 saved test records:
104 subscribers and 801 non-subscribers. Preprocessing learned only from training
data. No search, calibration, threshold optimization, or test-driven reselection
was performed; **random forest remains the CV-selected model**.

## Held-out classification and score metrics

AP is scikit-learn average precision computed from original positive-class
probabilities, not trapezoidal area under the plotted precision–recall curve.
ROC-AUC also uses original probabilities, preserving score ties. Precision,
recall, F1, and confusion counts use the frozen rule p_yes >= 0.5. Positive class
is encoded yes=1; confusion-matrix label order is [0, 1].

| Frozen model | AP | ROC-AUC | Precision | Recall | F1 | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Constant-prior baseline | 0.114917 | 0.500000 | 0.000000 | 0.000000 | 0.000000 | 801 | 0 | 104 | 0 |
| Logistic regression | 0.305830 | 0.683196 | 0.592593 | 0.153846 | 0.244275 | 790 | 11 | 88 | 16 |
| Decision tree | 0.277661 | 0.630348 | 0.580645 | 0.173077 | 0.266667 | 788 | 13 | 86 | 18 |
| Random forest (CV-selected) | 0.342238 | 0.698322 | 0.722222 | 0.125000 | 0.213115 | 796 | 5 | 91 | 13 |

Source: [test metrics](../outputs/tables/test_metrics.csv).

The selected forest has the highest held-out AP and ROC-AUC among these frozen
models. At the fixed threshold, however, it predicts only 18 positives, including
13 subscribers and five non-subscribers: precision is 72.22%, but recall is only
12.50%, with 91 subscribers missed. Logistic regression and decision tree both
have higher recall and F1; decision tree reaches recall 17.31% and F1 0.266667.
These comparisons do not change the preselected model or threshold.

The baseline assigns every record the training subscriber prior
(417/3,616, about 0.115321), which is below 0.5. It therefore predicts no positives.
Precision, recall, and F1 deliberately use zero_division=0. Its AP equals test
prevalence, and its ROC-AUC is 0.5; no jitter or unique ranks are substituted for
the tied probability scores.

## Top-20% contact budget

For every model, k=ceil(0.2 * 905)=181 and the actual contact fraction is
181/905=20%. Ranking sorts positive-class probability descending, then original
source-row ID ascending for exact ties. True labels never determine membership.

| Frozen model | Selected records | Selected subscribers | Precision at 20% | Capture at 20% | Lift at 20% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Constant-prior baseline | 181 | 24 | 13.26% | 23.08% | 1.153846 |
| Logistic regression | 181 | 43 | 23.76% | 41.35% | 2.067308 |
| Decision tree | 181 | 44 | 24.31% | 42.31% | 2.115385 |
| Random forest (CV-selected) | 181 | 51 | 28.18% | 49.04% | 2.451923 |

Source: [ranking results](../outputs/tables/top20_results.csv).

The selected forest concentrates 51 of 104 observed subscribers into the 181
selected records. Capture is 51/104=49.04%, precision is 51/181=28.18%, and lift is
(51/104)/(181/905)=2.451923. This budget selection differs from threshold-based
classification: its 181 records include all 18 threshold-positive records and
additional lower-scored records. The two flags are stored separately.

The **analytical random-contact reference** is an expectation, not an observed
classifier ranking: expected capture is 20%, expected precision is 104/905=11.49%,
expected lift is 1, and expected selected subscribers is
181 * (104/905)=**20.8**. A fractional expected count is valid. The constant-prior
classifier instead ranks tied records by source ID and happens to select 24
subscribers, so its observed 23.08% capture is distinct from this random reference.

## Reproducibility and interpretation limits

[Saved predictions](../outputs/tables/test_predictions.csv) retain full probability
precision with 17 significant digits; reread them with pandas
float_precision="round_trip". Metrics, ranking tables, and all four figures derive
from those same prediction results. [Full gains curves](../outputs/tables/test_gains_curve.csv)
include the origin, the exact top-181 point, and the full-population endpoint.
[Evaluation summary](../outputs/evaluation_summary.json) records the frozen
selection checksum, source/split checksums, applied rules, partition counts,
runtime versions, and evaluation code hashes. Historical model-selection metadata
and prior artifacts remain unchanged.

CV scores also guided tuning; the figures and metrics here provide the held-out
assessment. Comparing frozen alternatives on the test set does not authorize
another search or replacement of the CV-selected model. Ranking lift measures
concentration of observed subscribers, not causal campaign uplift or revenue.
A random split of this historical sample does not establish performance on a
future campaign. The fixed threshold has low subscriber recall, and no threshold
adjustment or probability calibration was attempted.

No solver convergence warning or failed fit occurred. Local sandbox CPU-cache
and Matplotlib cache notices did not prevent execution. Evaluation can be rerun
with unchanged inputs and rules; there is no permanent test-set lock. The next
stage is the presentation-ready notebook and final submission preparation.
