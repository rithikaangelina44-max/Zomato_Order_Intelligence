# Part B — Stage 1: ETA regression

## Problem and baseline

The product goal is to show a delivery-time estimate customers can rely on.
This is a supervised regression problem with `delivery_time_min` as the target.
The primary metric is RMSE in minutes. The baseline predicts the training-set
mean (53.9166 minutes) for every order. Its test RMSE is
14.7496 minutes. The final model target is at least a 30%
reduction in test RMSE; this run reduced it by 62.18%, so the
criterion is met.

## Leakage register and features

The serving-time availability decision is to exclude observed `prep_time_min`
because the completed preparation duration is not known when the estimate is
shown. `rider_load` is retained because the assigned rider's current workload
is available at dispatch time. Restaurant average preparation time is joined
as `avg_prep_min`. Frequency counts are based on the training orders only and
are target-independent.

| Excluded column | Reason |
| --- | --- |
| order_id | Unique order identifier; not an order-time signal. |
| customer_id | Identifier; customer history is not part of this model. |
| restaurant_id | Raw identifier; represented by training frequency and restaurant attributes. |
| order_ts | Raw timestamp is transformed into hour and cyclical features. |
| delivery_time_min | Outcome/ETA target; unavailable before delivery. |
| cancelled | Outcome target; not known when the prediction is made. |
| refund_issued | Recorded after the order outcome; direct target leakage. |
| prep_time_min | Observed preparation duration; unavailable at order time. |
| is_value_outlier | Offline quality flag; not a serving-time input. |

`build_features` joins restaurant attributes, creates hour, peak-hour,
cyclical-hour, restaurant-frequency, distance-by-rain interaction and
distance-band features. Imputation, scaling and one-hot encoding are fitted
inside each training fold. Linear-family one-hot encoding drops the first
category, and the fitted linear design rank with intercept is
31 of 31; the full-column-rank assertion passed.

The ETA validation split is a single 80/20 split of the training portion with
`random_state=42`. CV tuning uses only its 80% development subset; validation
RMSE, random-forest comparisons and XGBoost early stopping use the same held-out
20%. The test set was not used for model selection.

## Linear and KNN results

The three largest absolute LinearRegression coefficients are below. Numeric
coefficients are minutes per one standard-deviation feature increase; dummy
coefficients are differences from the dropped baseline category.

| Feature | Coefficient (minutes) |
| --- | --- |
| categorical__weather_heavy_rain | 14.2589 |
| numeric__distance_km | 11.4853 |
| categorical__weather_rain | 6.1416 |

KNN selection used 5-fold shuffled CV (`random_state=42`):

| k | 5-fold mean RMSE | fold SD | validation RMSE |
| --- | --- | --- | --- |
| 3 | 8.1309 | 0.1501 | 7.8717 |
| 5 | 7.7535 | 0.2149 | 7.4977 |
| 7 | 7.5856 | 0.2094 | 7.2919 |
| 9 | 7.5381 | 0.2226 | 7.2396 |
| 11 | 7.5052 | 0.2279 | 7.1985 |
| 13 | 7.4875 | 0.2146 | 7.1823 |
| 15 | 7.4954 | 0.2271 | 7.2065 |
| 17 | 7.5057 | 0.2415 | 7.2022 |
| 19 | 7.5197 | 0.2350 | 7.1913 |
| 21 | 7.5293 | 0.2416 | 7.2275 |
| 23 | 7.5503 | 0.2304 | 7.2313 |
| 25 | 7.5693 | 0.2284 | 7.2592 |
| 27 | 7.5875 | 0.2256 | 7.2629 |
| 29 | 7.6100 | 0.2360 | 7.2837 |
| 31 | 7.6315 | 0.2396 | 7.3071 |

## Regularisation and tuning

Ridge used an exhaustive 10-value logarithmic alpha grid. Lasso and ElasticNet
used logarithmic alpha grids of at least eight values, with ElasticNet also
searching three L1 ratios.

| alpha | 5-fold mean RMSE | fold SD | validation RMSE |
| --- | --- | --- | --- |
| 0.001 | 5.4313 | 0.1783 | 5.4156 |
| 0.00464159 | 5.4313 | 0.1783 | 5.4156 |
| 0.0215443 | 5.4313 | 0.1783 | 5.4156 |
| 0.1 | 5.4313 | 0.1783 | 5.4155 |
| 0.464159 | 5.4313 | 0.1783 | 5.4153 |
| 2.15443 | 5.4313 | 0.1783 | 5.4142 |
| 10 | 5.4328 | 0.1782 | 5.4104 |
| 46.4159 | 5.4595 | 0.1772 | 5.4104 |
| 215.443 | 5.6458 | 0.1726 | 5.5157 |
| 1000 | 6.1475 | 0.1825 | 5.8992 |

| Model | Selected parameters | CV RMSE | Validation RMSE |
| --- | --- | --- | --- |
| Ridge | {"model__alpha": 0.46415888336127775} | 5.4313 | 5.4153 |
| Lasso | {"model__alpha": 0.013894954943731374} | 5.4260 | 5.4072 |
| ElasticNet | {"model__alpha": 0.003727593720314938, "model__l1_ratio": 0.8} | 5.4295 | 5.4101 |

Lasso set 9 coefficients exactly to zero:
numeric__items, numeric__restaurant_order_count, numeric__hour, numeric__hour_sin, categorical__city_Mumbai, categorical__city_Pune, categorical__payment_mode_cod, categorical__cuisine_North Indian, categorical__cuisine_Pizza.
Lasso can set coefficients to zero through its L1 penalty; Ridge's L2 penalty
shrinks coefficients but generally does not eliminate them.

The random-forest randomized search evaluated 20 configurations with 3-fold
CV. The selected candidate's OOB R-squared was
0.8338; its ETA-validation R-squared was
0.8351; its test R-squared (reporting only) was
0.8327. The impurity-based ranking is:

| Encoded feature | Impurity importance |
| --- | --- |
| numeric__distance_km | 0.687123 |
| numeric__avg_prep_min | 0.129049 |
| numeric__distance_rain_km | 0.057929 |
| numeric__rider_load | 0.028913 |
| numeric__peak_hour | 0.023978 |

Permutation importance on the validation set is:

| Input feature | Permutation importance (R2 decrease) |
| --- | --- |
| distance_km | 1.144357 |
| restaurant_id | 0.200008 |
| weather | 0.164532 |
| order_ts | 0.047149 |
| rider_load | 0.041199 |

The two rankings can differ because impurity importance favours split
opportunities, while permutation importance measures validation-score
sensitivity and can divide importance among correlated inputs.

XGBoost early stopping used only the shared ETA validation split and stopped at
iteration 175. Candidate validation comparison:

| Candidate | CV RMSE | Validation RMSE |
| --- | --- | --- |
| LinearRegression | 5.4313 | 5.4156 |
| KNeighborsRegressor | 7.4875 | 7.1823 |
| Ridge | 5.4313 | 5.4153 |
| Lasso | 5.4260 | 5.4072 |
| ElasticNet | 5.4295 | 5.4101 |
| RandomForestRegressor | 6.0125 | 5.8107 |
| XGBRegressor | 5.5771 | 5.4933 |

The selected pipeline is **Lasso**, chosen using validation RMSE.
Its validation RMSE before refitting was 5.4072 minutes.

## Final test results and error segments

The final selected model was refit on all training rows and evaluated on the
test set once. Test RMSE is 5.5784 minutes, MAE is
4.1475 minutes, and R-squared is 0.8569.
The typical absolute error is about 4.1 minutes.
Test residual mean (actual minus prediction) is 0.0065 minutes
and residual standard deviation is 5.5795 minutes.

By city:

| City | Test RMSE (minutes) |
| --- | --- |
| Bengaluru | 5.2802 |
| Delhi | 5.4767 |
| Hyderabad | 5.4304 |
| Mumbai | 5.4203 |
| Pune | 6.2555 |

Distance bands use short <2 km, medium 2–<5 km, and long >=5 km. Test orders
with missing distance are shown separately rather than assigned to a band:

| Distance segment | Orders | RMSE (minutes) | Residual SD |
| --- | --- | --- | --- |
| short | 535 | 4.1939 | 4.1965 |
| medium | 1076 | 4.7723 | 4.7737 |
| long | 690 | 5.6804 | 5.6831 |
| distance missing | 91 | 14.1637 | 14.1573 |

The segment with the largest RMSE is
distance missing. Error spread
widens across the short-to-long distance
bands in these results. Estimates should be presented as predictions with
uncertainty, especially for segments with larger errors. The model is limited
by synthetic data and missing operational context; the least reliable
segment is the one with the highest measured RMSE above.

## Reproducibility and artefact

`experiments/experiment_log.csv` contains 81 runs and uses
the SHA-256 of `data/train.csv` (6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411) in every row. Exactly one row
(`FINAL`) contains test metrics. The final pipeline is
`models/eta_pipeline.joblib`, 0.00 MB, SHA-256
`8dd781b7246b3aded8c7dfbe68bbbcdc9dffd06b2e977d64617ae51c060fc9b2`. Five test-row predictions were produced and finite:
50.01, 58.90, 57.56, 37.40, 58.10 minutes.
Never load a model file from an untrusted source.
