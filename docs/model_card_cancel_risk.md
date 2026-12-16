# Model card — cancellation risk

## Intended use
Prioritize proactive confirmation or human support for orders at elevated
cancellation risk. Predictions support staff decisions; they must not
automatically deny service or penalize a customer.

## Training data and method
The fitted pipeline uses the 9,568-row Part A training split, a stratified
five-fold model comparison and a threshold chosen from training out-of-fold
probabilities. The chosen cost threshold is 0.10. Test PR-AUC is
0.3292; the training cancellation rate is
0.0654. The positive class is `cancelled=1`.

## Performance by city

| City | Selection rate | True-positive rate | False-positive rate | Precision | Actual cancellations |
| --- | --- | --- | --- | --- | --- |
| Bengaluru | 0.1853 | 0.5152 | 0.1629 | 0.1771 | 33 |
| Delhi | 0.1489 | 0.5200 | 0.1271 | 0.1940 | 25 |
| Hyderabad | 0.1784 | 0.6897 | 0.1411 | 0.2632 | 29 |
| Mumbai | 0.2248 | 0.6552 | 0.1996 | 0.1610 | 29 |
| Pune | 0.1586 | 0.5366 | 0.1227 | 0.2933 | 41 |

## Limitations and ethical considerations
Cancellation is rare and can have causes not present in the data. A false
negative costs INR 120 and a false positive INR 15 under the assignment's
assumptions; those costs should be reviewed with operations. City-level rates
are noisy because positive counts are small. Human review, appeal and ongoing
fairness/drift monitoring are required.
