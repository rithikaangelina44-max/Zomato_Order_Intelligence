# Part E — Serving, MLOps and responsible AI

## API and release artifacts

`app/main.py` serves `/`, `/health`, `/info`, `/predict/eta`,
`/predict/cancel-risk` and `/support/ask`. Pydantic validates requests; models
and the cancellation threshold load once at startup. Both saved model
pipelines start with the training-time `build_features` transformer.
Prediction logs contain timestamp, model version, endpoint, prediction,
confidence and latency only; raw payloads and identifiers are not written.

Release gate feature count: 30 encoded features.

| Artifact | Size (MB) | Under 25 MB |
| --- | --- | --- |
| eta_pipeline.joblib | 0.0033 | yes |
| cancel_pipeline.joblib | 0.0034 | yes |
| cancel_mlp.pt | 0.0226 | yes |

## Release gates

Passing run (exit 0):

```text
PASS — No missing values after training-only imputation: missing cells in train_imputed.csv=0
PASS — Expected encoded feature count: found=30, expected=30
PASS — Binary cancellation target: observed classes=[0, 1]
PASS — No constant model feature: constant features=none
PASS — Minority share at least 5 percent: minority_share=0.0654, configured_minimum=0.0500
PASS — ETA RMSE reduction at least 30 percent: baseline_rmse=14.7496, model_rmse=5.5784, reduction=0.6218
PASS — Cancellation PR-AUC at least twice positive rate: test_pr_auc=0.3292, 2x_train_positive_rate=0.1309
PASS — Cancellation probabilities contain no NaN: probability_count=2392
PASS — Cancellation labels are binary: observed labels=[0, 1]
PASS — ETA predictions are positive: minimum ETA=21.9899
```

Deliberately failing run (exit 1), with `items` set
constant in a copy of the training input:

```text
Deliberate failure input: all training items set to 1.
PASS — No missing values after training-only imputation: missing cells in train_imputed.csv=0
PASS — Expected encoded feature count: found=30, expected=30
PASS — Binary cancellation target: observed classes=[0, 1]
FAIL — No constant model feature: constant features=['numeric__items']
PASS — Minority share at least 5 percent: minority_share=0.0654, configured_minimum=0.0500
PASS — ETA RMSE reduction at least 30 percent: baseline_rmse=14.7496, model_rmse=5.5784, reduction=0.6218
PASS — Cancellation PR-AUC at least twice positive rate: test_pr_auc=0.3292, 2x_train_positive_rate=0.1309
PASS — Cancellation probabilities contain no NaN: probability_count=2392
PASS — Cancellation labels are binary: observed labels=[0, 1]
PASS — ETA predictions are positive: minimum ETA=21.9899
```

The 5% minority-share threshold is configurable because real cancellation
rates can be naturally rare; it is a conservative data-quality warning, not
a requirement that the event rate itself be artificially increased.

## Fairness

The threshold-selected test-set cancellation metrics by city are:

| City | Selection rate | True-positive rate | False-positive rate | Precision | Actual cancellations |
| --- | --- | --- | --- | --- | --- |
| Bengaluru | 0.1853 | 0.5152 | 0.1629 | 0.1771 | 33 |
| Delhi | 0.1489 | 0.5200 | 0.1271 | 0.1940 | 25 |
| Hyderabad | 0.1784 | 0.6897 | 0.1411 | 0.2632 | 29 |
| Mumbai | 0.2248 | 0.6552 | 0.1996 | 0.1610 | 29 |
| Pune | 0.1586 | 0.5366 | 0.1227 | 0.2933 | 41 |

Demographic parity difference: 0.0759; equal-opportunity difference: 0.1745; selection ratio: 0.6624 (flagged below 0.80).

The number of actual cancelled examples by city is shown above and can be
small, so the rate estimates are noisy and are not proof of discriminatory
impact. A mitigation is to calibrate/adjust an operating policy by group only
after a larger, reviewed sample; that trade-off may change false-positive and
false-negative costs and requires legal/ethical review.

## Drift monitoring

Reference data are `data/train.csv`; current data are `data/test.csv`.
`prep_time_min` remains monitored as an input even though the leakage register
excludes it from the model. The weather PSI uses `clear`, `rain`, `heavy_rain`
and a separate missing category (193 reference and
46 test rows).

Unshifted comparison:

| Input | Model feature? | Bins used | KS statistic | KS p-value | PSI | Drift status |
| --- | --- | --- | --- | --- | --- | --- |
| items | yes | 6 | 0.008048 | 0.99962 | 0.000744 | no drift |
| order_value_inr | yes | 10 | 0.013273 | 0.886114 | 0.001676 | no drift |
| distance_km | yes | 10 | 0.014177 | 0.847073 | 0.003085 | no drift |
| prep_time_min | no | 10 | 0.014361 | 0.832381 | 0.002971 | no drift |
| rider_load | yes | 5 | 0.004769 | 1 | 0.000899 | no drift |
| promo_used | yes | 1 | 0.008048 | 0.99962 | 0.000000 | no drift |
| weather | yes | 4 | N/A | N/A | 0.000682 | no drift |

Shifted comparison (distance increased by 4 km and heavy rain set to exactly
25% with seed 42):

| Input | Model feature? | Bins used | KS statistic | KS p-value | PSI | Drift status |
| --- | --- | --- | --- | --- | --- | --- |
| items | yes | 6 | 0.008048 | 0.99962 | 0.000744 | no drift |
| order_value_inr | yes | 10 | 0.013273 | 0.886114 | 0.001676 | no drift |
| distance_km | yes | 10 | 0.617845 | 3.40905e-321 | 9.536578 | significant drift |
| prep_time_min | no | 10 | 0.014361 | 0.832381 | 0.002971 | no drift |
| rider_load | yes | 5 | 0.004769 | 1 | 0.000899 | no drift |
| promo_used | yes | 1 | 0.008048 | 0.99962 | 0.000000 | no drift |
| weather | yes | 4 | N/A | N/A | 0.232559 | significant drift |

Retraining rule: investigate any PSI above 0.1 and confirm the shift against
business context and delayed labels; begin a controlled retraining evaluation
when PSI exceeds 0.2 or predictive performance falls below its release gate.
Deploy a retrained model only after the same leakage, fairness and release
checks pass.

## Privacy

Pseudonymisation replaces direct identifiers with linkable tokens while a
separate key exists; anonymisation removes the ability to link records back to
people. Prediction logs store **no identifiers at all**, rather than
pseudonymising them, because the API does not need identifiers for monitoring.

| Data file | Column/key | Classification | Decision | Reason |
| --- | --- | --- | --- | --- |
| orders.csv | order_id | direct identifier (synthetic stable key) | Exclude from logs; restrict access in analysis. | Links a row to an order, customer, restaurant, user or ticket. |
| orders.csv | customer_id | direct identifier (synthetic stable key) | Exclude from logs; restrict access in analysis. | Links a row to an order, customer, restaurant, user or ticket. |
| orders.csv | restaurant_id | direct identifier (synthetic stable key) | Exclude from logs; restrict access in analysis. | Links a row to an order, customer, restaurant, user or ticket. |
| orders.csv | order_ts | quasi-identifier | Use only for the stated project purpose. | May contribute to re-identification when combined. |
| orders.csv | city | quasi-identifier | Use only for the stated project purpose. | May contribute to re-identification when combined. |
| orders.csv | items | quasi-identifier | Use only for the stated project purpose. | May contribute to re-identification when combined. |
| orders.csv | order_value_inr | quasi-identifier | Use only for the stated project purpose. | May contribute to re-identification when combined. |
| orders.csv | distance_km | quasi-identifier | Use only for the stated project purpose. | May contribute to re-identification when combined. |
| orders.csv | prep_time_min | quasi-identifier | Use only for the stated project purpose. | May contribute to re-identification when combined. |
| orders.csv | rider_load | quasi-identifier | Use only for the stated project purpose. | May contribute to re-identification when combined. |
| orders.csv | weather | quasi-identifier | Use only for the stated project purpose. | May contribute to re-identification when combined. |
| orders.csv | payment_mode | quasi-identifier | Use only for the stated project purpose. | May contribute to re-identification when combined. |
| orders.csv | promo_used | non-identifying | Retain only as needed for model or evaluation. | No direct person identifier in this synthetic dataset. |
| orders.csv | delivery_time_min | quasi-identifier | Use only for the stated project purpose. | May contribute to re-identification when combined. |
| orders.csv | cancelled | non-identifying | Retain only as needed for model or evaluation. | No direct person identifier in this synthetic dataset. |
| orders.csv | refund_issued | non-identifying | Retain only as needed for model or evaluation. | No direct person identifier in this synthetic dataset. |
| customers.csv | customer_id | direct identifier (synthetic stable key) | Exclude from logs; restrict access in analysis. | Links a row to an order, customer, restaurant, user or ticket. |
| customers.csv | city | quasi-identifier | Use only for the stated project purpose. | May contribute to re-identification when combined. |
| customers.csv | monthly_orders | quasi-identifier | Use only for the stated project purpose. | May contribute to re-identification when combined. |
| customers.csv | avg_order_value_inr | quasi-identifier | Use only for the stated project purpose. | May contribute to re-identification when combined. |
| customers.csv | promo_share | quasi-identifier | Use only for the stated project purpose. | May contribute to re-identification when combined. |
| customers.csv | late_night_share | quasi-identifier | Use only for the stated project purpose. | May contribute to re-identification when combined. |
| restaurants.csv | restaurant_id | direct identifier (synthetic stable key) | Exclude from logs; restrict access in analysis. | Links a row to an order, customer, restaurant, user or ticket. |
| restaurants.csv | cuisine | non-identifying | Retain only as needed for model or evaluation. | No direct person identifier in this synthetic dataset. |
| restaurants.csv | rating | non-identifying | Retain only as needed for model or evaluation. | No direct person identifier in this synthetic dataset. |
| restaurants.csv | avg_prep_min | non-identifying | Retain only as needed for model or evaluation. | No direct person identifier in this synthetic dataset. |
| restaurants.csv | price_tier | non-identifying | Retain only as needed for model or evaluation. | No direct person identifier in this synthetic dataset. |
| interactions.csv | user_id | direct identifier (synthetic stable key) | Exclude from logs; restrict access in analysis. | Links a row to an order, customer, restaurant, user or ticket. |
| interactions.csv | restaurant_id | direct identifier (synthetic stable key) | Exclude from logs; restrict access in analysis. | Links a row to an order, customer, restaurant, user or ticket. |
| interactions.csv | rating | non-identifying | Retain only as needed for model or evaluation. | No direct person identifier in this synthetic dataset. |
| tickets.csv | ticket_id | direct identifier (synthetic stable key) | Exclude from logs; restrict access in analysis. | Links a row to an order, customer, restaurant, user or ticket. |
| tickets.csv | text | quasi-identifier | Use only for the stated project purpose. | May contribute to re-identification when combined. |
| tickets.csv | category | non-identifying | Retain only as needed for model or evaluation. | No direct person identifier in this synthetic dataset. |
| anomaly_truth.csv | order_id | direct identifier (synthetic stable key) | Exclude from logs; restrict access in analysis. | Links a row to an order, customer, restaurant, user or ticket. |
| help_center.json | doc_id | non-identifying | Retain; do not log customer questions. | Policy content or synthetic evaluation text/id, not a person identifier. |
| help_center.json | text | non-identifying | Retain; do not log customer questions. | Policy content or synthetic evaluation text/id, not a person identifier. |
| golden_set.json | expected_doc_id | non-identifying | Retain; do not log customer questions. | Policy content or synthetic evaluation text/id, not a person identifier. |
| golden_set.json | question | non-identifying | Retain; do not log customer questions. | Policy content or synthetic evaluation text/id, not a person identifier. |
| oos_questions.json | question | non-identifying | Retain; do not log customer questions. | Policy content or synthetic evaluation text/id, not a person identifier. |
| oos_questions.json | type | non-identifying | Retain; do not log customer questions. | Policy content or synthetic evaluation text/id, not a person identifier. |

## Packaging, Docker and verification

The `Dockerfile` installs pinned dependencies before copying source code and
starts Uvicorn on port 8000. Docker build and run evidence:
Docker is unavailable in this environment (`docker` executable was not found). The Dockerfile is included; its build/run could not be executed here. The API is verified locally.

Commands when Docker is available:

```powershell
docker build -t zomato-order-intelligence .
docker run --rm -p 8000:8000 zomato-order-intelligence
curl http://localhost:8000/health
```

The API parity and 200-request latency results are appended by
`tests/api_checks.py` after it runs.

## API latency and monitoring

The 200-request cancellation-risk simulation measured P50 16.674 ms, P95 20.515 ms and P99 30.057 ms. P99 exposes tail latency that a mean can hide. The monitoring gauge for the last 100 cancellation predictions was 0.4000.

## API latency and monitoring

The 200-request cancellation-risk simulation measured P50 16.570 ms, P95 17.580 ms and P99 18.158 ms. P99 exposes tail latency that a mean can hide. The monitoring gauge for the last 100 cancellation predictions was 0.4000.
