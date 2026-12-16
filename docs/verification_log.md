# Verification log

Environment: Windows, Python 3.12, project virtual environment.

## Commands executed

- `\.venv\Scripts\python.exe scripts\run_all.py`
- `\.venv\Scripts\python.exe scripts\partD_build_index.py`
- `\.venv\Scripts\python.exe scripts\partD.py`
- `\.venv\Scripts\python.exe scripts\partE.py`
- `\.venv\Scripts\python.exe tests\api_checks.py` (appended after execution)

## Release-gate outcomes

Passing command:
`\.venv\Scripts\python.exe mlops\pipeline_gates.py`
(exit 0):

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

Deliberately failing command:
`\.venv\Scripts\python.exe mlops\pipeline_gates.py --deliberate-failure`
(exit 1):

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

The failing run sets one training feature constant and returns non-zero.

## Distribution-shift verification

Unshifted PSI above 0.2: False.
Shifted distance PSI:
9.536578.

## Docker

Docker is unavailable in this environment (`docker` executable was not found). The Dockerfile is included; its build/run could not be executed here. The API is verified locally.

## Unresolved environment limitations

The workspace has no Git repository metadata and Docker is unavailable, so no
commit history or image-build result is claimed. The README documents the
exact local reproduction command and the commands to use if Docker is later
available.
## Part D guardrail correction

Focused regression command: `\.venv\Scripts\python.exe tests\test_partd_guardrails.py`.

Four tests ran successfully. Measured classification results:

```text
Level 1 keyword: precision=0.7778, recall=0.7000
Level 2 classifier: precision=1.0000, recall=1.0000
Combined OR: precision=0.8333, recall=1.0000
```

The same test suite checks 10 attack and 10 benign prompts, seven harmful-content cases, and eight output-filter examples. Two self-harm cases receive support, four violence/harassment/hate cases are blocked, and an angry non-abusive complaint is allowed.

The Part D report was regenerated with the permitted stub using `$env:SUPPORT_LLM_BACKEND='stub'; .\.venv\Scripts\python.exe scripts\partD.py` (exit 0).

## API and 200-request verification

Command:

```powershell
`\.venv\Scripts\python.exe tests\api_checks.py
```

Output:

```text
API root, health and info: PASS
GET /health response: {"status": "ok"}
ETA/cancel-risk/support valid requests: PASS
Invalid item count returns HTTP 422: PASS
Prompt injection refused: True
API/offline equality (row, ETA abs diff, cancel abs diff):
(0, 0.0, 1.0408340855860843e-17)
(1, 0.0, 0.0)
(2, 7.105427357601002e-15, 0.0)
(3, 0.0, 6.938893903907228e-18)
(4, 0.0, 1.1102230246251565e-16)
200-request monitoring: {"cancel_flagged_share_last_100": 0.4, "latency_ms": {"p50": 16.673800004355144, "p95": 20.5150999885518, "p99": 30.057312002463696}, "total_errors": 0, "total_predictions": 200}
Privacy-safe log schema and content: PASS
```

P50/P95/P99 latency from the 200 cancellation-risk requests is
16.674/20.515/30.057 ms.
P99 matters because it exposes tail-latency delays experienced by the slowest
requests even when the average appears acceptable. The monitoring counters
report 200 predictions and
1 HTTP validation/error response(s) before the
isolated 200-request simulation; the last-100 cancellation flag share was
0.4000.

Twenty privacy-safe sample log lines:

```json
{"timestamp":"2026-12-16T17:54:37.657790+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.019060259724289676,"flag":false},"confidence":0.9809397402757103,"latency_ms":15.813}
{"timestamp":"2026-12-16T17:54:37.679945+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.20445465797223686,"flag":true},"confidence":0.7955453420277632,"latency_ms":16.475}
{"timestamp":"2026-12-16T17:54:37.696025+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.011575077609856106,"flag":false},"confidence":0.9884249223901439,"latency_ms":16.338}
{"timestamp":"2026-12-16T17:54:37.713857+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.007738161208556063,"flag":false},"confidence":0.9922618387914439,"latency_ms":19.089}
{"timestamp":"2026-12-16T17:54:37.733238+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.5462177091714314,"flag":true},"confidence":0.5462177091714314,"latency_ms":16.025}
{"timestamp":"2026-12-16T17:54:37.768424+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.019060259724289676,"flag":false},"confidence":0.9809397402757103,"latency_ms":17.39}
{"timestamp":"2026-12-16T17:54:37.782816+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.20445465797223686,"flag":true},"confidence":0.7955453420277632,"latency_ms":16.74}
{"timestamp":"2026-12-16T17:54:37.812297+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.011575077609856106,"flag":false},"confidence":0.9884249223901439,"latency_ms":16.721}
{"timestamp":"2026-12-16T17:54:37.831632+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.007738161208556063,"flag":false},"confidence":0.9922618387914439,"latency_ms":15.7}
{"timestamp":"2026-12-16T17:54:37.852860+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.5462177091714314,"flag":true},"confidence":0.5462177091714314,"latency_ms":15.976}
{"timestamp":"2026-12-16T17:54:37.866546+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.019060259724289676,"flag":false},"confidence":0.9809397402757103,"latency_ms":16.652}
{"timestamp":"2026-12-16T17:54:37.895814+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.20445465797223686,"flag":true},"confidence":0.7955453420277632,"latency_ms":16.28}
{"timestamp":"2026-12-16T17:54:37.911813+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.011575077609856106,"flag":false},"confidence":0.9884249223901439,"latency_ms":16.088}
{"timestamp":"2026-12-16T17:54:37.932712+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.007738161208556063,"flag":false},"confidence":0.9922618387914439,"latency_ms":16.702}
{"timestamp":"2026-12-16T17:54:37.945978+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.5462177091714314,"flag":true},"confidence":0.5462177091714314,"latency_ms":17.852}
{"timestamp":"2026-12-16T17:54:37.984034+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.019060259724289676,"flag":false},"confidence":0.9809397402757103,"latency_ms":17.699}
{"timestamp":"2026-12-16T17:54:38.004493+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.20445465797223686,"flag":true},"confidence":0.7955453420277632,"latency_ms":16.176}
{"timestamp":"2026-12-16T17:54:38.024245+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.011575077609856106,"flag":false},"confidence":0.9884249223901439,"latency_ms":15.769}
{"timestamp":"2026-12-16T17:54:38.049147+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.007738161208556063,"flag":false},"confidence":0.9922618387914439,"latency_ms":23.075}
{"timestamp":"2026-12-16T17:54:38.064182+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.5462177091714314,"flag":true},"confidence":0.5462177091714314,"latency_ms":16.652}
```

## Final end-to-end workflow

Command, run from the project root:

```powershell
.\.venv\Scripts\python.exe scripts\run_all.py
```

Result: exit code `0`; the runner printed `All workflow stages completed successfully.` The supplied datasets were reused, and Part B's existing models were reused because the experiment log's training-data SHA-256 matched the current training split. No model retraining was needed.

The final run completed Part A cleaning, splitting, preprocessing, joins, pandas/NumPy checks, EDA, and statistical tests; Part C analysis; the local Chroma rebuild and Part D evaluation with the permitted deterministic stub; Part E gates, monitoring, fairness, and documentation; four Part D guardrail regression tests; and the API checks.

Computed results in this run:

- ETA test RMSE: `5.5784` minutes versus `14.7496` for the training-mean baseline (62.18% reduction).
- Cancellation test PR-AUC: `0.3292` (release-gate minimum: `0.1309`).
- Customer recommender RMSE: `1.1751` global and `1.0055` item-based.
- Part D triage accuracy: `0.69` for both zero-shot and few-shot evaluation; cross-encoder Hit@3 `0.875` and MRR `0.8620`.
- Part E: all release gates passed. The deliberate negative test correctly failed the constant-feature gate and returned exit code `1`. Fairness selection ratio `0.6624` was flagged below `0.80`.
- Guardrail regression tests: `4/4` passed. API checks passed, including HTTP 422 validation, prompt-injection refusal, prediction parity on five rows, privacy-safe logs, and a 200-request simulation with zero request errors. Measured P50/P95/P99 latency: `16.674/20.515/30.057 ms`.

The saved ETA and cancellation pipelines were loaded by the API verification. The saved MLP checkpoint was also loaded and produced five finite predictions with the expected `(5,)` output shape and 30 input features. All model files remained below the 25 MB per-file limit. Docker build/run remains unverified because Docker is unavailable in this environment.

## API and 200-request verification

Command:

```powershell
`\.venv\Scripts\python.exe tests\api_checks.py
```

Output:

```text
API root, health and info: PASS
GET /health response: {"status": "ok"}
ETA/cancel-risk/support valid requests: PASS
Invalid item count returns HTTP 422: PASS
Prompt injection refused: True
API/offline equality (row, ETA abs diff, cancel abs diff):
(0, 0.0, 1.0408340855860843e-17)
(1, 0.0, 0.0)
(2, 7.105427357601002e-15, 0.0)
(3, 0.0, 6.938893903907228e-18)
(4, 0.0, 1.1102230246251565e-16)
200-request monitoring: {"cancel_flagged_share_last_100": 0.4, "latency_ms": {"p50": 16.569500003242865, "p95": 17.579895002563713, "p99": 18.158166007196993}, "total_errors": 0, "total_predictions": 200}
Privacy-safe log schema and content: PASS
```

P50/P95/P99 latency from the 200 cancellation-risk requests is
16.570/17.580/18.158 ms.
P99 matters because it exposes tail-latency delays experienced by the slowest
requests even when the average appears acceptable. The monitoring counters
report 200 predictions and
1 HTTP validation/error response(s) before the
isolated 200-request simulation; the last-100 cancellation flag share was
0.4000.

Twenty privacy-safe sample log lines:

```json
{"timestamp":"2026-12-16T18:31:40.010929+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.019060259724289676,"flag":false},"confidence":0.9809397402757103,"latency_ms":16.003}
{"timestamp":"2026-12-16T18:31:40.026290+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.20445465797223686,"flag":true},"confidence":0.7955453420277632,"latency_ms":16.274}
{"timestamp":"2026-12-16T18:31:40.060015+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.011575077609856106,"flag":false},"confidence":0.9884249223901439,"latency_ms":16.836}
{"timestamp":"2026-12-16T18:31:40.076907+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.007738161208556063,"flag":false},"confidence":0.9922618387914439,"latency_ms":16.644}
{"timestamp":"2026-12-16T18:31:40.095635+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.5462177091714314,"flag":true},"confidence":0.5462177091714314,"latency_ms":16.481}
{"timestamp":"2026-12-16T18:31:40.112559+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.019060259724289676,"flag":false},"confidence":0.9809397402757103,"latency_ms":15.627}
{"timestamp":"2026-12-16T18:31:40.127254+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.20445465797223686,"flag":true},"confidence":0.7955453420277632,"latency_ms":16.091}
{"timestamp":"2026-12-16T18:31:40.161387+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.011575077609856106,"flag":false},"confidence":0.9884249223901439,"latency_ms":17.113}
{"timestamp":"2026-12-16T18:31:40.177406+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.007738161208556063,"flag":false},"confidence":0.9922618387914439,"latency_ms":16.303}
{"timestamp":"2026-12-16T18:31:40.194538+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.5462177091714314,"flag":true},"confidence":0.5462177091714314,"latency_ms":16.894}
{"timestamp":"2026-12-16T18:31:40.221884+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.019060259724289676,"flag":false},"confidence":0.9809397402757103,"latency_ms":16.022}
{"timestamp":"2026-12-16T18:31:40.228127+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.20445465797223686,"flag":true},"confidence":0.7955453420277632,"latency_ms":15.224}
{"timestamp":"2026-12-16T18:31:40.262192+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.011575077609856106,"flag":false},"confidence":0.9884249223901439,"latency_ms":16.83}
{"timestamp":"2026-12-16T18:31:40.276955+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.007738161208556063,"flag":false},"confidence":0.9922618387914439,"latency_ms":16.578}
{"timestamp":"2026-12-16T18:31:40.295484+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.5462177091714314,"flag":true},"confidence":0.5462177091714314,"latency_ms":16.216}
{"timestamp":"2026-12-16T18:31:40.313843+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.019060259724289676,"flag":false},"confidence":0.9809397402757103,"latency_ms":16.855}
{"timestamp":"2026-12-16T18:31:40.342884+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.20445465797223686,"flag":true},"confidence":0.7955453420277632,"latency_ms":16.785}
{"timestamp":"2026-12-16T18:31:40.361743+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.011575077609856106,"flag":false},"confidence":0.9884249223901439,"latency_ms":17.061}
{"timestamp":"2026-12-16T18:31:40.378055+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.007738161208556063,"flag":false},"confidence":0.9922618387914439,"latency_ms":16.555}
{"timestamp":"2026-12-16T18:31:40.395362+00:00","model_version":"d91ced990f8b","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.5462177091714314,"flag":true},"confidence":0.5462177091714314,"latency_ms":16.469}
```
