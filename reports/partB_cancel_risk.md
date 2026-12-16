# Part B — Stage 2: Cancellation risk

## Framing and imbalance

The positive class is `cancelled = 1`. Training counts are
{0: 8942, 1: 626}; test counts are {0: 2235, 1: 157}. The
never-cancelled dummy accuracy is 0.9344. The no-skill
precision-recall AUC equals the training positive rate, 0.0654.
Accuracy hides minority-class failures, and ROC-AUC can look strong despite
poor precision on rare positives; PR-AUC focuses on precision/recall for the
cancelled class and is the selection metric.

## Leakage audit

The deliberately leaky logistic regression had test ROC-AUC
0.9980. `delivery_time_min` is only observed after delivery and
`refund_issued` is recorded after the outcome, so neither is available at order
time. Both are excluded from all leak-free models. `prep_time_min` is also
excluded because it is an observed post-order duration; `rider_load` is kept
because it is observable by the time the order is dispatched.

| Excluded columns | Reason |
| --- | --- |
| order_id | Unique order identifier; not an order-time signal. |
| customer_id | Identifier; customer history is not part of this model. |
| restaurant_id | Raw identifier; represented by training frequency and restaurant attributes. |
| order_ts | Raw timestamp is transformed into hour and cyclical features. |
| delivery_time_min | Observed after the order outcome; unavailable at prediction time and excluded to prevent leakage. |
| cancelled | Outcome target; not known when the prediction is made. |
| refund_issued | Observed after the order outcome; unavailable at prediction time and excluded to prevent leakage. |
| prep_time_min | Observed preparation duration; unavailable at order time. |
| is_value_outlier | Offline quality flag; not a serving-time input. |

## Test-set logistic regression metrics

The following confusion-matrix hand calculations were asserted equal to the
scikit-learn precision, recall and F1 values.

| Model | Confusion matrix [[TN, FP], [FN, TP]] | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| LogisticRegression default | [[2228, 7], [144, 13]] | 0.6500 | 0.0828 | 0.1469 |
| LogisticRegression balanced | [[1656, 579], [41, 116]] | 0.1669 | 0.7389 | 0.2723 |

Five default-logistic predictions are shown as (order id, class at 0.5,
positive probability); they demonstrate that a class label is not a
probability:

[(100376, 0, 0.019060259724289666), (105045, 0, 0.20445465797223686), (105272, 0, 0.011575077609856106), (104708, 0, 0.0077381612085560565), (101619, 1, 0.5462177091714315)]

## Stratified 5-fold comparison

All approaches use the same `StratifiedKFold(n_splits=5, shuffle=True,
random_state=42)` splits. The SMOTE step is inside an
`imblearn.pipeline.Pipeline`, so it is fit only on each training fold. The
test set is never resampled or used for selection.

| Approach | Precision | Recall | F1 | PR-AUC | PR-AUC fold SD | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| LogisticRegression default | 0.5047 | 0.0511 | 0.0923 | 0.2642 | 0.0378 | 0.7799 |
| LogisticRegression balanced | 0.1533 | 0.6853 | 0.2505 | 0.2527 | 0.0349 | 0.7775 |
| LogisticRegression SMOTE | 0.1539 | 0.6870 | 0.2514 | 0.2532 | 0.0352 | 0.7749 |
| RandomForest balanced | 0.3932 | 0.1758 | 0.2423 | 0.2557 | 0.0367 | 0.7734 |
| XGBoost weighted | 0.1846 | 0.5193 | 0.2722 | 0.2385 | 0.0364 | 0.7592 |

The chosen approach is **LogisticRegression default**, selected by its highest mean
cross-validated PR-AUC (0.2642). The top two are
LogisticRegression default and RandomForest balanced; their mean difference is
0.0085, compared with a top-two fold standard deviation of
0.0378. This is
a near-tie; the highest mean PR-AUC still wins.

## Tree pruning

The hand-computed root Gini impurity is 0.12229161; the tree reports
0.12229161; the assertion within 1e-9 passed.

| Tree | Train PR-AUC | Test PR-AUC |
| --- | --- | --- |
| Unpruned | 1.0000 | 0.0874 |
| Pruned (depth 4, leaf 50) | 0.2033 | 0.2071 |

The train-test PR-AUC gap changed from
0.9126 (unpruned) to
-0.0038 (pruned).

Pruned tree rules (depth at most four):

```text
|--- numeric__distance_km <= 1.52
|   |--- categorical__payment_mode_cod <= 0.50
|   |   |--- numeric__order_value_inr <= 0.02
|   |   |   |--- numeric__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- numeric__order_value_inr >  0.02
|   |   |   |--- numeric__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- categorical__payment_mode_cod >  0.50
|   |   |--- numeric__rider_load <= 1.78
|   |   |   |--- numeric__order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- numeric__rider_load >  1.78
|   |   |   |--- class: 0
|--- numeric__distance_km >  1.52
|   |--- numeric__rider_load <= 0.36
|   |   |--- categorical__payment_mode_cod <= 0.50
|   |   |   |--- numeric__order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- categorical__payment_mode_cod >  0.50
|   |   |   |--- class: 0
|   |--- numeric__rider_load >  0.36
|   |   |--- numeric__order_value_inr <= -0.16
|   |   |   |--- numeric__distance_km <= 2.19
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__distance_km >  2.19
|   |   |   |   |--- class: 0
|   |   |--- numeric__order_value_inr >  -0.16
|   |   |   |--- numeric__hour_cos <= -1.08
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__hour_cos >  -1.08
|   |   |   |   |--- class: 0
```

## Business-cost threshold

False negatives cost INR 120; false positives cost INR
15. Threshold selection used only training out-of-fold
probabilities, sweeping 0.05 to 0.95 in increments of 0.01. The selected
threshold is 0.10; its OOF cost was
INR 5675.17 per 1,000 orders.

| Threshold | OOF cost (INR per 1,000 orders) |
| --- | --- |
| 0.05 | 6847.83 |
| 0.06 | 6380.64 |
| 0.07 | 6051.42 |
| 0.08 | 5857.02 |
| 0.09 | 5684.57 |
| 0.10 | 5675.17 |
| 0.11 | 5675.17 |
| 0.12 | 5704.95 |
| 0.13 | 5698.68 |
| 0.14 | 5794.31 |
| 0.15 | 5853.89 |
| 0.16 | 5916.60 |
| 0.17 | 5971.47 |
| 0.18 | 6016.93 |
| 0.19 | 6048.29 |
| 0.20 | 6184.68 |
| 0.21 | 6250.52 |
| 0.22 | 6355.56 |
| 0.23 | 6394.75 |
| 0.24 | 6430.81 |
| 0.25 | 6437.08 |
| 0.26 | 6490.38 |
| 0.27 | 6535.85 |
| 0.28 | 6626.78 |
| 0.29 | 6631.48 |
| 0.30 | 6670.67 |
| 0.31 | 6727.11 |
| 0.32 | 6727.11 |
| 0.33 | 6786.68 |
| 0.34 | 6899.56 |
| 0.35 | 6949.73 |
| 0.36 | 7039.09 |
| 0.37 | 7104.93 |
| 0.38 | 7136.29 |
| 0.39 | 7140.99 |
| 0.40 | 7173.91 |
| 0.41 | 7216.24 |
| 0.42 | 7233.49 |
| 0.43 | 7261.71 |
| 0.44 | 7277.38 |
| 0.45 | 7319.71 |
| 0.46 | 7316.58 |
| 0.47 | 7349.50 |
| 0.48 | 7398.10 |
| 0.49 | 7473.35 |
| 0.50 | 7506.27 |
| 0.51 | 7528.22 |
| 0.52 | 7562.71 |
| 0.53 | 7598.77 |
| 0.54 | 7592.50 |
| 0.55 | 7601.90 |
| 0.56 | 7620.71 |
| 0.57 | 7656.77 |
| 0.58 | 7663.04 |
| 0.59 | 7672.45 |
| 0.60 | 7706.94 |
| 0.61 | 7703.80 |
| 0.62 | 7728.89 |
| 0.63 | 7764.95 |
| 0.64 | 7764.95 |
| 0.65 | 7775.92 |
| 0.66 | 7775.92 |
| 0.67 | 7799.44 |
| 0.68 | 7796.30 |
| 0.69 | 7794.73 |
| 0.70 | 7794.73 |
| 0.71 | 7807.27 |
| 0.72 | 7807.27 |
| 0.73 | 7807.27 |
| 0.74 | 7807.27 |
| 0.75 | 7807.27 |
| 0.76 | 7807.27 |
| 0.77 | 7805.71 |
| 0.78 | 7818.25 |
| 0.79 | 7815.11 |
| 0.80 | 7815.11 |
| 0.81 | 7815.11 |
| 0.82 | 7815.11 |
| 0.83 | 7815.11 |
| 0.84 | 7815.11 |
| 0.85 | 7813.55 |
| 0.86 | 7813.55 |
| 0.87 | 7826.09 |
| 0.88 | 7826.09 |
| 0.89 | 7826.09 |
| 0.90 | 7826.09 |
| 0.91 | 7851.17 |
| 0.92 | 7851.17 |
| 0.93 | 7851.17 |
| 0.94 | 7851.17 |
| 0.95 | 7851.17 |

Applying the fixed threshold and, for comparison, 0.5 to the test set:

| Threshold | Cost/1,000 INR | Precision | Recall | Confusion matrix |
| --- | --- | --- | --- | --- |
| 0.10 | 5449.41 | 0.2106 | 0.5796 | [[1894, 341], [66, 91]] |
| 0.50 | 7267.98 | 0.6500 | 0.0828 | [[2228, 7], [144, 13]] |

The threshold is stored in `models/cancel_threshold.json`.

## SHAP explanation

The XGBoost tree explainer reports raw-margin contributions; for each example,
base value plus all feature SHAP values was asserted to equal the raw log-odds
margin within 1e-4.

| Feature | Mean absolute SHAP value |
| --- | --- |
| numeric__rider_load | 0.524919 |
| numeric__distance_km | 0.518549 |
| numeric__order_value_inr | 0.495916 |
| categorical__payment_mode_cod | 0.447072 |
| numeric__promo_used | 0.272721 |

| Test order | Order ID | Risk probability | Base value | Top three signed contributions | Raw margin |
| --- | --- | --- | --- | --- | --- |
| Highest risk | 106784 | 0.9601 | 0.14042 | numeric__distance_km: +1.10953; categorical__payment_mode_cod: +0.70713; numeric__rider_load: +0.49723 | 3.18181 |
| Near-median risk | 109905 | 0.2208 | 0.14042 | numeric__order_value_inr: -0.62122; categorical__payment_mode_cod: -0.37429; numeric__rider_load: -0.27334 | -1.26123 |
| Lowest risk | 104266 | 0.0037 | 0.14042 | numeric__rider_load: -1.42760; numeric__avg_prep_min: -1.22867; numeric__promo_used: -0.76531 | -5.60524 |

Highest risk order 106784 has a model risk of 96.0%; the largest drivers are numeric__distance_km, categorical__payment_mode_cod, numeric__rider_load. Near-median risk order 109905 has a model risk of 22.1%; the largest drivers are numeric__order_value_inr, categorical__payment_mode_cod, numeric__rider_load. Lowest risk order 104266 has a model risk of 0.4%; the largest drivers are numeric__rider_load, numeric__avg_prep_min, numeric__promo_used.

## Saved model

The selected pipeline is `LogisticRegression default` with `build_features` as its first
step. `models/cancel_pipeline.joblib` is 0.00 MB; the saved
threshold contains the explicit business costs. Models should only be loaded
from trusted project artifacts.
