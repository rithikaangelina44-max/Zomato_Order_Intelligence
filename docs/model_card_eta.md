# Model card — ETA regression

## Intended use
Show a delivery-time estimate before delivery using order-time information.
This is a decision-support estimate, not a guarantee or a driver-performance
score.

## Training data and method
The model was trained on the Part A training split (9568 rows) with training-only feature engineering and preprocessing. The
serving pipeline embeds `build_features` and training-derived restaurant
frequency counts. Observed `prep_time_min`, customer/order identifiers and
post-outcome fields are excluded; current `rider_load` is retained as known at
dispatch.

## Performance
Held-out test RMSE: 5.5784 minutes; MAE: 4.1475 minutes.

| City | Rows | RMSE (minutes) | MAE (minutes) |
| --- | --- | --- | --- |
| Bengaluru | 518 | 5.2802 | 4.0970 |
| Delhi | 450 | 5.4767 | 4.0312 |
| Hyderabad | 426 | 5.4304 | 3.8691 |
| Mumbai | 525 | 5.4203 | 4.0845 |
| Pune | 473 | 6.2555 | 4.6342 |

## Limitations and ethical considerations
The synthetic dataset may not represent live traffic, restaurant capacity or
seasonal shifts. RMSE hides individual tail errors; display a range in the
product and monitor segment errors. ETA confidence in logs is a model-level
validation-reliability proxy, not a calibrated per-order probability.
