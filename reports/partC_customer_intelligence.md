# Part C — Customer intelligence

## Customer segmentation

The four behavioural fields were standardized before K-Means. Every candidate
used 10 initializations and `random_state=42`. The elbow curvature is largest
at K=3; the Dunn-index maximum selects K=3. The chosen K is
supported by both the reduction pattern in WCSS and the separation-to-diameter
measure, rather than inertia alone.

| K | Within-cluster sum of squares | Dunn index |
| --- | --- | --- |
| 2 | 3587.042519 | 0.174048 |
| 3 | 900.642647 | 0.334182 |
| 4 | 811.790502 | 0.010842 |
| 5 | 741.751326 | 0.013770 |
| 6 | 702.148664 | 0.028165 |
| 7 | 667.213076 | 0.028165 |

### Segment profiles and actions

All reported feature means are in their original units.

| Business segment | Size | Mean monthly orders | Mean order value INR | Mean promo share | Mean late-night share | Recommended action |
| --- | --- | --- | --- | --- | --- | --- |
| Premium spenders | 338 | 5.076 | 647.268 | 0.150 | 0.402 | Promote premium restaurants and high-value bundles. |
| Value-conscious occasional diners | 842 | 3.063 | 280.618 | 0.101 | 0.054 | Recommend affordable nearby options to build order frequency. |
| Frequent regulars | 620 | 9.008 | 421.314 | 0.451 | 0.097 | Offer loyalty rewards that encourage repeat orders. |

### PCA

All four PCA component variance ratios are
0.534105, 0.404573, 0.033699, 0.027622.
3 components retain at least 95% of the variance.

| Segment | PC1 variance ratio | PC2 variance ratio | Centroid PC1 | Centroid PC2 |
| --- | --- | --- | --- | --- |
| Premium spenders | 0.534105 | 0.404573 | 1.433960 | 2.230463 |
| Value-conscious occasional diners | 0.534105 | 0.404573 | -1.510578 | 0.039807 |
| Frequent regulars | 0.534105 | 0.404573 | 1.269723 | -1.270023 |

PCA is a linear projection, so it can miss nonlinear relationships among the
behavioural variables. Its two-dimensional view also discards variance, so
nearby plotted centroids do not prove that the original customer profiles are
identical.

## Abnormal-basket detection

The three detectors were applied to the cleaned orders after median-imputing
only the five numeric detector inputs. `anomaly_truth.csv` was used only for
scoring.

| Method | Flagged | True positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Absolute z-score > 3 | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| Order-value IQR | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| Isolation Forest (0.01) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

Sensitivity to Isolation Forest contamination:

| Isolation Forest contamination | Flagged | True positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 0.01 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| 0.02 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

I would deploy **Absolute z-score** based on the measured precision/recall/F1
trade-off above. A z-score rule can fail when order value is strongly skewed
or when many extreme values mask the mean and standard deviation; Part A
reports pre-log order-value skewness 10.5778, and the detector
comparison shows the resulting effect on this dataset.

## Item-based restaurant recommendation

The rating panel has 19694 ratings across 2996
users and 80 restaurants, giving sparsity 0.9178. The
80/20 holdout uses seed 42. User means and item cosine similarities were fit
only on the training ratings for both RMSEs. Mean-centred unrated entries were
zero; predictions used at most ten positively similar rated neighbours,
ordered by similarity then restaurant ID, with absolute similarities in the
denominator.

Global-mean test RMSE: 1.175105. Item-based test RMSE:
1.005450. The item model is
lower than the global baseline.
At this sparsity, many user-item pairs have no direct ratings, so fallback to
user/global means remains important.

For final recommendation lists, the item model was refit on all ratings and
excluded every restaurant already rated by each user. Predictions are sorted
by six-decimal rounded rating descending, then restaurant ID ascending:

| User ID | Rank | Restaurant ID | Predicted rating |
| --- | --- | --- | --- |
| 1 | 1 | 71 | 2.469076 |
| 1 | 2 | 58 | 2.343936 |
| 1 | 3 | 56 | 2.288605 |
| 1 | 4 | 46 | 2.282392 |
| 1 | 5 | 6 | 2.278685 |
| 2 | 1 | 42 | 4.781524 |
| 2 | 2 | 68 | 4.723649 |
| 2 | 3 | 10 | 4.698831 |
| 2 | 4 | 8 | 4.680101 |
| 2 | 5 | 59 | 4.644614 |
| 3 | 1 | 1 | 4.000000 |
| 3 | 2 | 11 | 4.000000 |
| 3 | 3 | 12 | 4.000000 |
| 3 | 4 | 13 | 4.000000 |
| 3 | 5 | 14 | 4.000000 |
