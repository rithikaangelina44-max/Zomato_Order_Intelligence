"""Run release gates and generate drift, fairness and responsibility reports."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
)

from mlops.drift import drift_table, format_table, make_shifted_test


ROOT = Path(__file__).resolve().parents[1]


def markdown_table(headers, rows):
    lines = [
        "| " + " | ".join(str(item) for item in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend(
        "| " + " | ".join(str(item) for item in row) + " |"
        for row in rows
    )
    return "\n".join(lines)


def run_gate_command(deliberate_failure=False):
    arguments = [
        sys.executable,
        str(ROOT / "mlops" / "pipeline_gates.py"),
    ]
    if deliberate_failure:
        arguments.append("--deliberate-failure")
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT)
    return subprocess.run(
        arguments,
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )


def privacy_table():
    source_files = [
        "orders.csv",
        "customers.csv",
        "restaurants.csv",
        "interactions.csv",
        "tickets.csv",
        "anomaly_truth.csv",
    ]
    rows = []
    direct_ids = {
        "order_id",
        "customer_id",
        "restaurant_id",
        "user_id",
        "ticket_id",
    }
    quasi_fields = {
        "order_ts",
        "city",
        "text",
        "question",
        "items",
        "order_value_inr",
        "distance_km",
        "prep_time_min",
        "rider_load",
        "weather",
        "payment_mode",
        "delivery_time_min",
        "monthly_orders",
        "avg_order_value_inr",
        "promo_share",
        "late_night_share",
    }
    for filename in source_files:
        path = ROOT / "data" / filename
        columns = pd.read_csv(path, nrows=0).columns.tolist()
        for column in columns:
            if column in direct_ids:
                category = "direct identifier (synthetic stable key)"
                decision = "Exclude from logs; restrict access in analysis."
                reason = "Links a row to an order, customer, restaurant, user or ticket."
            elif column in quasi_fields:
                category = "quasi-identifier"
                decision = "Use only for the stated project purpose."
                reason = "May contribute to re-identification when combined."
            else:
                category = "non-identifying"
                decision = "Retain only as needed for model or evaluation."
                reason = "No direct person identifier in this synthetic dataset."
            rows.append((filename, column, category, decision, reason))

    json_files = [
        "help_center.json",
        "golden_set.json",
        "oos_questions.json",
    ]
    for filename in json_files:
        with (ROOT / "data" / filename).open(encoding="utf-8") as file:
            value = json.load(file)
        keys = sorted(value[0].keys()) if isinstance(value, list) else sorted(value.keys())
        for key in keys:
            rows.append((
                filename,
                key,
                "non-identifying",
                "Retain; do not log customer questions.",
                "Policy content or synthetic evaluation text/id, not a person identifier.",
            ))
    return rows


def main():
    reports = ROOT / "reports"
    docs = ROOT / "docs"
    models_dir = ROOT / "models"
    reports.mkdir(exist_ok=True)
    docs.mkdir(exist_ok=True)

    # Check that production artifacts are current and that each saved model
    # embeds the same training-time feature builder as the offline pipeline.
    eta_pipeline = joblib.load(models_dir / "eta_pipeline.joblib")
    cancel_pipeline = joblib.load(models_dir / "cancel_pipeline.joblib")
    assert list(eta_pipeline.named_steps)[0] == "build_features"
    assert list(cancel_pipeline.named_steps)[0] == "build_features"
    expected_features = (
        len(cancel_pipeline.named_steps["preprocess"].get_feature_names_out())
    )
    model_sizes = {
        name: (models_dir / name).stat().st_size / (1024 * 1024)
        for name in [
            "eta_pipeline.joblib",
            "cancel_pipeline.joblib",
            "cancel_mlp.pt",
        ]
    }
    assert all(size < 25 for size in model_sizes.values())

    passing = run_gate_command()
    failing = run_gate_command(deliberate_failure=True)
    print(passing.stdout, end="")
    print("Passing gate exit code:", passing.returncode)
    print(failing.stdout, end="")
    print("Deliberately failing gate exit code:", failing.returncode)
    assert passing.returncode == 0
    assert failing.returncode != 0
    assert (
        "FAIL" in failing.stdout
        and "No constant model feature" in failing.stdout
    )

    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    shifted = make_shifted_test(test)
    unshifted_results = drift_table(train, test)
    shifted_results = drift_table(train, shifted)
    assert any(
        row["feature"] == "distance_km"
        and row["status"] == "significant drift"
        for row in shifted_results
    )
    assert not any(
        row["status"] == "significant drift" for row in unshifted_results
    )
    missing_weather_reference = int(train["weather"].isna().sum())
    missing_weather_test = int(test["weather"].isna().sum())
    unshifted_table = format_table(unshifted_results)
    shifted_table = format_table(shifted_results)

    threshold_data = json.loads(
        (models_dir / "cancel_threshold.json").read_text(encoding="utf-8")
    )
    threshold = float(threshold_data["threshold"])
    x_test = test.drop(columns=["cancelled"])
    y_test = test["cancelled"].astype(int).to_numpy()
    probability = cancel_pipeline.predict_proba(x_test)[:, 1]
    prediction = (probability >= threshold).astype(int)
    city_rows = []
    for city, indices in test.groupby("city").groups.items():
        positions = test.index.get_indexer(indices)
        truth = y_test[positions]
        predicted = prediction[positions]
        matrix = confusion_matrix(truth, predicted, labels=[0, 1])
        tn, fp, fn, tp = matrix.ravel()
        city_rows.append((
            city,
            f"{predicted.mean():.4f}",
            f"{tp / (tp + fn):.4f}" if tp + fn else "N/A",
            f"{fp / (fp + tn):.4f}" if fp + tn else "N/A",
            f"{tp / (tp + fp):.4f}" if tp + fp else "N/A",
            int(tp + fn),
        ))
    selection_rates = [float(row[1]) for row in city_rows]
    tprs = [float(row[2]) for row in city_rows if row[2] != "N/A"]
    demographic_parity = max(selection_rates) - min(selection_rates)
    equal_opportunity = max(tprs) - min(tprs)
    selection_ratio = (
        min(selection_rates) / max(selection_rates)
        if max(selection_rates) else 0.0
    )
    fairness_table = markdown_table(
        [
            "City",
            "Selection rate",
            "True-positive rate",
            "False-positive rate",
            "Precision",
            "Actual cancellations",
        ],
        city_rows,
    )
    fairness_summary = (
        f"Demographic parity difference: {demographic_parity:.4f}; "
        f"equal-opportunity difference: {equal_opportunity:.4f}; "
        f"selection ratio: {selection_ratio:.4f} "
        f"({'flagged below 0.80' if selection_ratio < 0.80 else 'not below 0.80'})."
    )

    eta_test = pd.read_csv(ROOT / "data" / "test.csv")
    eta_prediction = eta_pipeline.predict(
        eta_test.drop(columns=["delivery_time_min"])
    )
    eta_target = eta_test["delivery_time_min"].to_numpy()
    eta_rmse = float(np.sqrt(mean_squared_error(eta_target, eta_prediction)))
    eta_mae = float(mean_absolute_error(eta_target, eta_prediction))
    eta_test["prediction"] = eta_prediction
    eta_test["absolute_error"] = np.abs(
        eta_test["delivery_time_min"] - eta_test["prediction"]
    )
    eta_city_rows = [
        (
            city,
            len(group),
            f"{np.sqrt(np.mean((group['delivery_time_min'] - group['prediction']) ** 2)):.4f}",
            f"{group['absolute_error'].mean():.4f}",
        )
        for city, group in eta_test.groupby("city")
    ]
    cancellation_pr_auc = float(
        average_precision_score(y_test, probability)
    )

    oversight_rows = []
    bands = [
        (f"below threshold (< {threshold:.2f})", 0.0, threshold, "No action"),
        (f"threshold to 0.50 ({threshold:.2f}–0.50)", threshold, 0.5, "Proactive confirmation message"),
        ("0.50 and above", 0.5, 1.0000001, "Human support call"),
    ]
    for label, lower, upper, action in bands:
        mask = (probability >= lower) & (probability < upper)
        actual = y_test[mask]
        predicted_band = prediction[mask]
        false_negatives = int(((actual == 1) & (predicted_band == 0)).sum())
        false_positives = int(((actual == 0) & (predicted_band == 1)).sum())
        volume_per_1000 = float(mask.mean() * 1000)
        estimated_cost_per_1000 = float(
            (120 * false_negatives + 15 * false_positives)
            / max(len(y_test), 1) * 1000
        )
        oversight_rows.append((
            label,
            action,
            f"{volume_per_1000:.1f}",
            false_negatives,
            false_positives,
            f"{estimated_cost_per_1000:.2f}",
        ))
    oversight_table = markdown_table(
        [
            "Risk band",
            "Action",
            "Orders per 1,000",
            "False negatives in test band",
            "False positives in test band",
            "Observed cost per 1,000 (INR)",
        ],
        oversight_rows,
    )

    privacy_rows = privacy_table()
    privacy = markdown_table(
        ["Data file", "Column/key", "Classification", "Decision", "Reason"],
        privacy_rows,
    )

    docker_available = shutil.which("docker") is not None
    if docker_available:
        docker_note = (
            "Docker was found. The Dockerfile is present; image build and "
            "container health must be verified separately."
        )
    else:
        docker_note = (
            "Docker is unavailable in this environment (`docker` executable "
            "was not found). The Dockerfile is included; its build/run could "
            "not be executed here. The API is verified locally."
        )

    model_card_eta = f"""# Model card — ETA regression

## Intended use
Show a delivery-time estimate before delivery using order-time information.
This is a decision-support estimate, not a guarantee or a driver-performance
score.

## Training data and method
The model was trained on the Part A training split ({len(pd.read_csv(ROOT / 'data' / 'train.csv'))} rows) with training-only feature engineering and preprocessing. The
serving pipeline embeds `build_features` and training-derived restaurant
frequency counts. Observed `prep_time_min`, customer/order identifiers and
post-outcome fields are excluded; current `rider_load` is retained as known at
dispatch.

## Performance
Held-out test RMSE: {eta_rmse:.4f} minutes; MAE: {eta_mae:.4f} minutes.

{markdown_table(["City", "Rows", "RMSE (minutes)", "MAE (minutes)"], eta_city_rows)}

## Limitations and ethical considerations
The synthetic dataset may not represent live traffic, restaurant capacity or
seasonal shifts. RMSE hides individual tail errors; display a range in the
product and monitor segment errors. ETA confidence in logs is a model-level
validation-reliability proxy, not a calibrated per-order probability.
"""
    cancel_card = f"""# Model card — cancellation risk

## Intended use
Prioritize proactive confirmation or human support for orders at elevated
cancellation risk. Predictions support staff decisions; they must not
automatically deny service or penalize a customer.

## Training data and method
The fitted pipeline uses the 9,568-row Part A training split, a stratified
five-fold model comparison and a threshold chosen from training out-of-fold
probabilities. The chosen cost threshold is {threshold:.2f}. Test PR-AUC is
{cancellation_pr_auc:.4f}; the training cancellation rate is
{train['cancelled'].mean():.4f}. The positive class is `cancelled=1`.

## Performance by city

{fairness_table}

## Limitations and ethical considerations
Cancellation is rare and can have causes not present in the data. A false
negative costs INR 120 and a false positive INR 15 under the assignment's
assumptions; those costs should be reviewed with operations. City-level rates
are noisy because positive counts are small. Human review, appeal and ongoing
fairness/drift monitoring are required.
"""
    (docs / "model_card_eta.md").write_text(model_card_eta, encoding="utf-8")
    (docs / "model_card_cancel_risk.md").write_text(cancel_card, encoding="utf-8")

    decisions = f"""# Model and product decisions

## Decision records

1. **Context:** delivery estimates must be available before arrival.
   **Decision:** exclude observed `prep_time_min`, keep dispatch-time
   `rider_load`, and transform the timestamp to hour features.
   **Consequence:** serving inputs remain order-time/dispatch-time fields;
   preparation duration cannot leak into predictions.
2. **Context:** cancellation is a rare outcome with asymmetric costs.
   **Decision:** select by stratified 5-fold PR-AUC and choose the operating
   threshold using training out-of-fold business cost (INR 120 false negative,
   INR 15 false positive).
   **Consequence:** test data remains untouched until final reporting; the
   alert threshold is cost-sensitive rather than fixed at 0.5.
3. **Context:** policy answers must not invent terms and no paid API is
   available.
   **Decision:** use local MiniLM embeddings, local Qwen 0.5B generation,
   Chroma cosine retrieval, a similarity refusal threshold and output guards.
   **Consequence:** assistant output is traceable to local policy text and
   can refuse unsupported questions.

## Risk register

| Risk | Likelihood/impact | Mitigation |
| --- | --- | --- |
| ETA or cancellation drift | Medium/high | Compare input distributions and monitor performance after labels arrive. |
| Unequal cancellation flags across cities | Medium/high | Publish city metrics, inspect small denominators and retain human review. |
| Unsupported or manipulated policy answers | Medium/high | Similarity refusal, input/output guards, sources and escalation to support. |
| Personal data in logs | Low/high | Log only aggregate prediction metadata; exclude request bodies and identifiers. |

## Human oversight policy

The bands use the cost-selected threshold {threshold:.2f}; 0.50 is the
secondary escalation boundary. Volumes and observed assignment-cost estimates
are measured on the held-out test set:

{oversight_table}
"""
    (docs / "decisions.md").write_text(decisions, encoding="utf-8")

    part_e_report = f"""# Part E — Serving, MLOps and responsible AI

## API and release artifacts

`app/main.py` serves `/`, `/health`, `/info`, `/predict/eta`,
`/predict/cancel-risk` and `/support/ask`. Pydantic validates requests; models
and the cancellation threshold load once at startup. Both saved model
pipelines start with the training-time `build_features` transformer.
Prediction logs contain timestamp, model version, endpoint, prediction,
confidence and latency only; raw payloads and identifiers are not written.

Release gate feature count: {expected_features} encoded features.

{markdown_table(["Artifact", "Size (MB)", "Under 25 MB"], [(name, f"{size:.4f}", "yes" if size < 25 else "no") for name, size in model_sizes.items()])}

## Release gates

Passing run (exit {passing.returncode}):

```text
{passing.stdout.rstrip()}
```

Deliberately failing run (exit {failing.returncode}), with `items` set
constant in a copy of the training input:

```text
{failing.stdout.rstrip()}
```

The 5% minority-share threshold is configurable because real cancellation
rates can be naturally rare; it is a conservative data-quality warning, not
a requirement that the event rate itself be artificially increased.

## Fairness

The threshold-selected test-set cancellation metrics by city are:

{fairness_table}

{fairness_summary}

The number of actual cancelled examples by city is shown above and can be
small, so the rate estimates are noisy and are not proof of discriminatory
impact. A mitigation is to calibrate/adjust an operating policy by group only
after a larger, reviewed sample; that trade-off may change false-positive and
false-negative costs and requires legal/ethical review.

## Drift monitoring

Reference data are `data/train.csv`; current data are `data/test.csv`.
`prep_time_min` remains monitored as an input even though the leakage register
excludes it from the model. The weather PSI uses `clear`, `rain`, `heavy_rain`
and a separate missing category ({missing_weather_reference} reference and
{missing_weather_test} test rows).

Unshifted comparison:

{unshifted_table}

Shifted comparison (distance increased by 4 km and heavy rain set to exactly
25% with seed 42):

{shifted_table}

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

{privacy}

## Packaging, Docker and verification

The `Dockerfile` installs pinned dependencies before copying source code and
starts Uvicorn on port 8000. Docker build and run evidence:
{docker_note}

Commands when Docker is available:

```powershell
docker build -t zomato-order-intelligence .
docker run --rm -p 8000:8000 zomato-order-intelligence
curl http://localhost:8000/health
```

The API parity and 200-request latency results are appended by
`tests/api_checks.py` after it runs.
"""
    (reports / "partE_serving_and_responsible_ai.md").write_text(
        part_e_report, encoding="utf-8"
    )

    verification = f"""# Verification log

Environment: Windows, Python 3.12, project virtual environment.

## Commands executed

- `\\.venv\\Scripts\\python.exe scripts\\run_all.py`
- `\\.venv\\Scripts\\python.exe scripts\\partD_build_index.py`
- `\\.venv\\Scripts\\python.exe scripts\\partD.py`
- `\\.venv\\Scripts\\python.exe scripts\\partE.py`
- `\\.venv\\Scripts\\python.exe tests\\api_checks.py` (appended after execution)

## Release-gate outcomes

Passing command:
`\\.venv\\Scripts\\python.exe mlops\\pipeline_gates.py`
(exit {passing.returncode}):

```text
{passing.stdout.rstrip()}
```

Deliberately failing command:
`\\.venv\\Scripts\\python.exe mlops\\pipeline_gates.py --deliberate-failure`
(exit {failing.returncode}):

```text
{failing.stdout.rstrip()}
```

The failing run sets one training feature constant and returns non-zero.

## Distribution-shift verification

Unshifted PSI above 0.2: {any(row["status"] == "significant drift" for row in unshifted_results)}.
Shifted distance PSI:
{next(row["psi"] for row in shifted_results if row["feature"] == "distance_km"):.6f}.

## Docker

{docker_note}

## Unresolved environment limitations

The workspace has no Git repository metadata and Docker is unavailable, so no
commit history or image-build result is claimed. The README documents the
exact local reproduction command and the commands to use if Docker is later
available.
"""
    (docs / "verification_log.md").write_text(
        verification, encoding="utf-8"
    )
    print("Data quality expected encoded features:", expected_features)
    print("Passing gate exit:", passing.returncode)
    print("Deliberate failing gate exit:", failing.returncode)
    print("Fairness:", fairness_summary)
    print("Drift unshifted:", [
        (row["feature"], row["psi"], row["status"])
        for row in unshifted_results
    ])
    print("Drift shifted:", [
        (row["feature"], row["psi"], row["status"])
        for row in shifted_results
    ])
    print("Created model cards, decisions, Part E report and verification log.")


if __name__ == "__main__":
    main()
