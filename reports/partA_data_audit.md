# Part A – Data Audit

## Cleaning log

| Cleaning step | Rows remaining | Missing cells |
|---|---:|---:|
| 0. Raw input | 12400 | 1245 |
| 1. Remove exact duplicates | 12000 | 1200 |
| 2. Standardise strings | 12000 | 1440 |
| 3. Correct data types | 12000 | 1440 |
| 4. Remove impossible values | 11960 | 1437 |
| 5. Add outlier flags (training) | 9568 | 1148 |
| 5. Add outlier flags (testing) | 2392 | 289 |
| 6. Impute values (training) | 9568 | 0 |
| 6. Impute values (testing) | 2392 | 0 |

## Exploratory analysis

### Skewness before and after log1p

| Feature | Skewness Before Log | Skewness After Log |
| --- | --- | --- |
| delivery_time_min | 0.7172603700916855 | -0.07300647402698163 |
| order_value_inr | 10.577800763130497 | 0.6740517240349297 |

### Three features most correlated with delivery time

| Feature | Correlation |
| --- | --- |
| distance_km | 0.7820053774561737 |
| prep_time_min | 0.370282423991802 |
| rider_load | 0.1914502981866998 |

## Data quality report

| Dimension | Defect | Count | Cleaning action |
| --- | --- | --- | --- |
| Accuracy | 25 zero-item rows and 15 negative-distance rows | 40 | Step 4 removed zero-item rows and negative distances |
| Completeness | Missing input values or text NA in 1382 rows (240 text-NA weather rows; 1437 missing cells remain after cleaning) | 1382 | Step 2 converts text NA; imputation uses training-only values |
| Consistency | 400 duplicate rows and 4408 rows with date, city or order-value formatting inconsistencies | 4808 | Steps 1-3 deduplicate, standardise strings, parse dates and convert order values |
| Timeliness | Timestamps outside 2026-01-01 through 2026-04-30 or in the future | 0 | Step 3 parsed and checked the required timestamp window |

## Hypothesis tests

All tests use a significance level of 0.05. Shapiro-Wilk normality checks use reproducible samples of 500 training rows per group.

| Test | H0 | H1 | Statistic | P-value | Alpha | Decision | Business interpretation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Clear delivery-time normality (Shapiro-Wilk) | Delivery times follow a normal distribution. | Delivery times do not follow a normal distribution. | 0.9658234930893045 | 2.1746674247198946e-09 | 0.05 | Reject H0 | The sample departs from normality, so use a non-parametric comparison if either weather group fails this check. |
| Rain delivery-time normality (Shapiro-Wilk) | Delivery times follow a normal distribution. | Delivery times do not follow a normal distribution. | 0.9823438117105063 | 9.231737566086038e-06 | 0.05 | Reject H0 | The sample departs from normality, so use a non-parametric comparison if either weather group fails this check. |
| Clear vs rain delivery-time comparison | Delivery times are not different between clear and rainy weather. | Delivery times are different between clear and rainy weather. | 89128.5 | 3.9959561395613865e-15 | 0.05 | Reject H0 | There is evidence that delivery times differ by weather. This association alone does not prove weather caused the difference. |
| Bengaluru delivery-time normality (Shapiro-Wilk) | Delivery times follow a normal distribution. | Delivery times do not follow a normal distribution. | 0.9673061457095852 | 4.1141294917603096e-09 | 0.05 | Reject H0 | This city sample departs from normality; a non-parametric across-city comparison may be more appropriate. |
| Delhi delivery-time normality (Shapiro-Wilk) | Delivery times follow a normal distribution. | Delivery times do not follow a normal distribution. | 0.9723556572591713 | 4.1511733998019944e-08 | 0.05 | Reject H0 | This city sample departs from normality; a non-parametric across-city comparison may be more appropriate. |
| Hyderabad delivery-time normality (Shapiro-Wilk) | Delivery times follow a normal distribution. | Delivery times do not follow a normal distribution. | 0.9827341337452895 | 1.1738303404531628e-05 | 0.05 | Reject H0 | This city sample departs from normality; a non-parametric across-city comparison may be more appropriate. |
| Mumbai delivery-time normality (Shapiro-Wilk) | Delivery times follow a normal distribution. | Delivery times do not follow a normal distribution. | 0.9756178438073079 | 2.111928592882072e-07 | 0.05 | Reject H0 | This city sample departs from normality; a non-parametric across-city comparison may be more appropriate. |
| Pune delivery-time normality (Shapiro-Wilk) | Delivery times follow a normal distribution. | Delivery times do not follow a normal distribution. | 0.9600629937455165 | 2.1222241590353954e-10 | 0.05 | Reject H0 | This city sample departs from normality; a non-parametric across-city comparison may be more appropriate. |
| Delivery-time comparison across cities | Delivery times do not differ across cities. | At least one city has a different delivery-time distribution. | 5.532146443409905 | 0.23691819911781212 | 0.05 | Fail to reject H0 | This sample does not provide enough evidence of a delivery-time difference across cities. |
| Payment mode vs cancellation (chi-square test) | Payment mode and cancellation are independent. | Payment mode and cancellation are associated. | 182.22491195400076 | 2.9172325184655284e-39 | 0.05 | Reject H0 | Cancellation rates are associated with payment mode in this data. Association does not prove that payment mode causes cancellation. |

### Observed payment and cancellation frequencies

| payment_mode | 0 | 1 |
| --- | --- | --- |
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

### Expected frequencies under independence

| payment_mode | 0 | 1 |
| --- | --- | --- |
| card | 1810.2690217391305 | 126.73097826086956 |
| cod | 1701.8584866220735 | 119.14151337792642 |
| upi | 4577.541387959866 | 320.4586120401338 |
| wallet | 852.3311036789298 | 59.668896321070235 |

### 95% confidence interval for mean delivery time

Formula: mean ± 1.96 × sample standard deviation / sqrt(n).

| Sample size | Mean delivery time (minutes) | Sample standard deviation | Lower 95% limit | Upper 95% limit |
| --- | --- | --- | --- | --- |
| 9568 | 53.91660744147157 | 14.557476799572802 | 53.62491068857798 | 54.20830419436516 |

The interval procedure is expected to cover the population mean in about 95% of repeated samples; it is not a 95% probability that this fixed interval contains the mean.

**Type I error:** concluding clear and rainy delivery times differ when they do not. **Type II error:** failing to detect a real clear-versus-rain difference.
