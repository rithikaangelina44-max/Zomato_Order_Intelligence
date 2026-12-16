# Zomato Order Intelligence Platform

Final-year capstone implementing delivery-time estimates, cancellation-risk
classification, customer intelligence, a policy support assistant, and an API
with release gates and monitoring. The supplied data are fictional and
synthetic; no real Zomato data or policies are used.

## Reproduce the project

From the repository root in PowerShell, install the pinned packages once:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The support assistant uses the free local
`sentence-transformers/all-MiniLM-L6-v2` embedding model and
`Qwen/Qwen2.5-0.5B-Instruct` instruction model. Hugging Face downloads happen
the first time the assistant runs and are cached locally. No paid API or
credentials are used. The cross-encoder is attempted locally; if it cannot be
downloaded or run, the rubric-permitted result is the hybrid ranking unchanged.
To keep the reproducible workflow responsive on a CPU-only machine, the master
runner uses the assignment-permitted deterministic local stub for generation
and security classification; sentence embeddings and retrieval still run
locally. Run a standalone support evaluation with the local Qwen model by
setting `$env:SUPPORT_LLM_BACKEND = 'local'` before `scripts\partD.py`.

Run the complete workflow with one command:

```powershell
.\.venv\Scripts\python.exe scripts\run_all.py
```

The runner sets `PYTHONPATH`, runs from this project root, preserves the
provided source datasets, displays each stage, and stops with a non-zero exit
code on the first failure. It does **not** run `data/generate_data.py`.

The workflow stages and their current measured outcomes:

| Stage | Script | One-line result |
| --- | --- | --- |
| Part A cleaning | `scripts/partA_clean.py` | 12,400 raw rows -> 11,960 cleaned rows. |
| Part A split and preprocessing | `scripts/partA_split.py`, `scripts/partA_preprocess.py` | 9,568 training / 2,392 test rows; training-only outlier fences and imputations. |
| Part A merge, aggregation, NumPy, EDA, statistics | `scripts/partA_merge.py`, `scripts/partA_aggregation.py`, `scripts/partA_numpy.py`, `scripts/partA_eda.py`, `scripts/partA_statistics.py` | Both merges match; NumPy/Pandas agreement is asserted; audit and statistical report generated. |
| Part B ETA | `scripts/partB_eta.py` | Test RMSE 5.5784 minutes versus 14.7496 baseline (62.18% reduction). |
| Part B cancellation | `scripts/partB_cancel.py` | Best CV PR-AUC 0.2642; cost-selected threshold 0.10; test PR-AUC 0.3292. |
| Part B neural challenger | `scripts/partB_neural.py` | PyTorch parameter count 4,289; test PR-AUC 0.2900 and cost INR 11,538.46 per 1,000. |
| Part C customer intelligence | `scripts/partC_intelligence.py` | K=3; item-based recommender test RMSE 1.0055 versus 1.1751 global mean. |
| Part D index and assistant | `scripts/partD_build_index.py`, `scripts/partD.py` | Build normalized local embeddings and evaluate triage, retrieval, guardrails and grounded answers. |
| Part E | `scripts/partE.py`, `tests/api_checks.py` | Run release gates, drift/fairness analysis, API parity checks and 200-request monitoring. |

Part D/E result tables are written from executed data to
`reports/partD_support_assistant.md`,
`reports/partE_serving_and_responsible_ai.md`, and
`docs/verification_log.md`.

To run the API after the models and retrieval index have been built:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` locally to inspect the request schemas.
If the local Chroma index is not present (it is intentionally excluded from
Git), rebuild it once without retraining the saved prediction models:

```powershell
.\.venv\Scripts\python.exe scripts\partD_build_index.py
```

## Demonstrate the project with Streamlit

Install or update the project dependencies in the virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Start the existing FastAPI backend in the first PowerShell terminal. The
deterministic local support stub avoids requiring a paid API or downloading a
large text-generation model for a quick demonstration; it still serves
answers through the real `/support/ask` API route and existing local retrieval
index.

```powershell
$env:SUPPORT_LLM_BACKEND = 'stub'
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In a second terminal, start the Streamlit dashboard:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\dashboard.py --server.address 127.0.0.1 --server.port 8501
```

Open `http://127.0.0.1:8501`. The dashboard uses the actual FastAPI routes
`/predict/eta`, `/predict/cancel-risk`, and `/support/ask`; its order fields
follow the `OrderRequest` schema in `app/main.py`. It displays the model's
returned cancellation flag and threshold rather than inventing risk
categories. Performance figures are read from the Part B reports. Both
services use the saved models and project data; these commands do not retrain
models or regenerate datasets.

### Try the three dashboard features

1. Select **Delivery Time**, fill the order form, and choose **Predict delivery
   time**. The returned estimate is shown in minutes.
2. Select **Cancellation Risk**, submit an order, and review the returned
   probability, model flag, and threshold.
3. Select **Customer Support**, enter a question about a supported policy, and
   choose **Ask support assistant**. The API answer and returned policy source
   IDs are displayed.

For an automated API check covering ETA, cancellation risk, and support (plus
input validation, API/model parity, and monitoring), start with the same
environment setting used for the API, then run:

```powershell
$env:SUPPORT_LLM_BACKEND = 'stub'
.\.venv\Scripts\python.exe tests\api_checks.py
```

The script uses the saved models and current test split; it does not retrain
models or regenerate datasets.

## Project architecture

- `data/`: raw synthetic inputs, generated reference datasets and derived
  Part A splits. `data/generate_data.py` retains its required seed 2026.
- `src/`: cleaning, feature engineering and assistant retrieval helpers.
- `scripts/`: runnable Part A–E stages and the end-to-end runner.
- `experiments/`: reproducible ETA experiment log.
- `models/`: saved ETA and cancellation pipelines, selected threshold and
  PyTorch challenger (each required model is kept below 25 MB).
- `prompts/`: ticket-triage, grounded-answer and evaluation prompts.
- `app/`, `guardrails/`, `mlops/`: FastAPI service, input/output protections,
  release gates, drift measures and privacy-safe monitoring.
- `tests/`: plain Python API assertions, including offline/serving parity.
- `reports/`, `docs/`: computed reports, model cards, decisions and
  verification log.
- `chroma_store/`: local persisted Chroma collection; ignored by Git and
  rebuilt by `scripts/partD_build_index.py`.
- `logs/predictions.jsonl`: runtime prediction metadata; ignored by Git and
  contains no raw payloads or identifiers.

## Data dictionary

| File | Columns and meaning |
| --- | --- |
| `orders.csv` (raw, deliberately dirty) | `order_id` order identifier; `customer_id` joins to customers; `restaurant_id` joins to restaurants; `order_ts` timestamp stored in year-first and day-first text formats; `city` has whitespace/case/spelling variants; `items` item count; `order_value_inr` order value in INR, sometimes stored as text; `distance_km` restaurant-to-customer distance; `prep_time_min` preparation duration; `rider_load` orders already assigned to rider; `weather` clear/rain/heavy_rain or text `NA`; `payment_mode`; `promo_used` binary promotion flag; `delivery_time_min` ETA target; `cancelled` cancellation target; `refund_issued` post-outcome field and leakage risk. |
| `restaurants.csv` | `restaurant_id`, `cuisine`, restaurant `rating`, `avg_prep_min`, `price_tier`. |
| `customers.csv` | `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`; behavioural inputs for Part C segmentation. |
| `interactions.csv` | `user_id`, `restaurant_id`, `rating` (1–5); a separate rating panel, not the customer table. |
| `tickets.csv` | `ticket_id`, ticket `text`, and one of six support categories. |
| `help_center.json` | 18 policy entries with `doc_id` and policy `text`. |
| `golden_set.json` | 16 retrieval questions with the expected policy `expected_doc_id`. |
| `anomaly_truth.csv` | Injected anomaly `order_id` values; used only to score Part C anomaly detectors. |
| `oos_questions.json` | Eight authored out-of-scope assistant questions for threshold evaluation. |

Part A derived data include `orders_clean.csv`, the stratified `train.csv` and
`test.csv`, training-statistic `train_imputed.csv` and `test_imputed.csv`, and
`train_merged.csv`. The imputed test split is for required preprocessing
checks; model evaluation uses the original split and preprocessing inside
training folds.

## Verified results currently in the reports

- Part A: 12,400 raw rows; 400 exact duplicates removed; 40 impossible rows
  removed; 11,960 cleaned rows. Split sizes are 9,568 / 2,392, and both
  restaurant/customer joins have no unmatched rows.
- Part B ETA: test RMSE 5.5784 minutes, MAE 4.1475 minutes and R² 0.8569;
  training-mean baseline RMSE 14.7496 minutes.
- Part B cancellation: training positive share 0.0654; selected CV model is
  default logistic regression (5-fold PR-AUC 0.2642); the training out-of-fold
  cost threshold is 0.10.
- Part B neural challenger: same test set and Stage 2 threshold; MLP test
  PR-AUC 0.2900 and INR 11,538.46 per 1,000 versus Stage 2 PR-AUC 0.3292 and
  INR 5,449.41 per 1,000. Stage 2 is the more economical model at that
  operating point.
- Part C: Dunn index selected K=3; order-value z-score F1=1.0000 against the
  injected truth; item-based recommendation RMSE 1.0055 versus global-mean
  RMSE 1.1751.

These are execution results, not guarantees about real-world performance.
Parts D/E numbers and API timing are generated and recorded by the reproduction
workflow; see their reports and the verification log for the actual run.

## Environment limitation

Docker is not installed in the current environment, so a Docker image build
could not be verified. This limitation is recorded in
`docs/verification_log.md`.
