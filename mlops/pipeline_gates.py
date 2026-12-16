"""Release gates for data quality, model performance and safe outputs."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error


ROOT = Path(__file__).resolve().parents[1]


def _check(name, passed, reason):
    return {"name": name, "passed": bool(passed), "reason": str(reason)}


def data_quality_gate(
    train=None,
    imputed=None,
    expected_feature_count=None,
    minimum_minority_share=0.05,
):
    train = (
        pd.read_csv(ROOT / "data" / "train.csv")
        if train is None else train.copy()
    )
    imputed = (
        pd.read_csv(ROOT / "data" / "train_imputed.csv")
        if imputed is None else imputed.copy()
    )
    pipeline = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
    feature_names = pipeline.named_steps[
        "preprocess"
    ].get_feature_names_out()
    expected_feature_count = (
        len(feature_names)
        if expected_feature_count is None else expected_feature_count
    )
    x_raw = train.drop(columns=["cancelled"])
    transformed = pipeline.named_steps["build_features"].transform(x_raw)
    transformed = pipeline.named_steps["preprocess"].transform(transformed)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    transformed = np.asarray(transformed, dtype=float)
    constant_columns = [
        feature_names[index]
        for index in range(transformed.shape[1])
        if np.isclose(np.nanstd(transformed[:, index]), 0.0, atol=1e-12)
    ]
    target_is_binary = set(train["cancelled"].dropna().unique()) <= {0, 1}
    minority_share = float(train["cancelled"].value_counts(normalize=True).min())

    checks = [
        _check(
            "No missing values after training-only imputation",
            int(imputed.isna().sum().sum()) == 0,
            f"missing cells in train_imputed.csv={int(imputed.isna().sum().sum())}",
        ),
        _check(
            "Expected encoded feature count",
            transformed.shape[1] == expected_feature_count,
            f"found={transformed.shape[1]}, expected={expected_feature_count}",
        ),
        _check(
            "Binary cancellation target",
            target_is_binary,
            f"observed classes={sorted(train['cancelled'].dropna().unique().tolist())}",
        ),
        _check(
            "No constant model feature",
            not constant_columns,
            f"constant features={constant_columns or 'none'}",
        ),
        _check(
            "Minority share at least 5 percent",
            minority_share >= minimum_minority_share,
            f"minority_share={minority_share:.4f}, "
            f"configured_minimum={minimum_minority_share:.4f}",
        ),
    ]
    return checks


def model_gate():
    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    y_train = train["delivery_time_min"].to_numpy()
    y_test = test["delivery_time_min"].to_numpy()
    x_test_eta = test.drop(columns=["delivery_time_min"])
    eta_pipeline = joblib.load(ROOT / "models" / "eta_pipeline.joblib")
    eta_predictions = eta_pipeline.predict(x_test_eta)
    baseline = float(np.sqrt(mean_squared_error(
        y_test, np.full(len(y_test), y_train.mean())
    )))
    eta_rmse = float(np.sqrt(mean_squared_error(y_test, eta_predictions)))
    eta_reduction = 1 - eta_rmse / baseline

    cancel_pipeline = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
    x_test_cancel = test.drop(columns=["cancelled"])
    cancel_probability = cancel_pipeline.predict_proba(x_test_cancel)[:, 1]
    cancel_pr_auc = float(average_precision_score(
        test["cancelled"], cancel_probability
    ))
    positive_rate = float(train["cancelled"].mean())
    checks = [
        _check(
            "ETA RMSE reduction at least 30 percent",
            eta_reduction >= 0.30,
            f"baseline_rmse={baseline:.4f}, model_rmse={eta_rmse:.4f}, "
            f"reduction={eta_reduction:.4f}",
        ),
        _check(
            "Cancellation PR-AUC at least twice positive rate",
            cancel_pr_auc >= 2 * positive_rate,
            f"test_pr_auc={cancel_pr_auc:.4f}, "
            f"2x_train_positive_rate={2 * positive_rate:.4f}",
        ),
        _check(
            "Cancellation probabilities contain no NaN",
            np.isfinite(cancel_probability).all(),
            f"probability_count={len(cancel_probability)}",
        ),
    ]
    return checks, eta_predictions, cancel_probability


def output_gate(eta_predictions, cancel_probability, threshold):
    cancel_labels = (cancel_probability >= threshold).astype(int)
    return [
        _check(
            "Cancellation labels are binary",
            set(np.unique(cancel_labels)) <= {0, 1},
            f"observed labels={sorted(np.unique(cancel_labels).tolist())}",
        ),
        _check(
            "ETA predictions are positive",
            bool(np.all(eta_predictions > 0)),
            f"minimum ETA={float(np.min(eta_predictions)):.4f}",
        ),
    ]


def run_gates(
    deliberate_failure=False,
    minimum_minority_share=0.05,
):
    train = pd.read_csv(ROOT / "data" / "train.csv")
    imputed = pd.read_csv(ROOT / "data" / "train_imputed.csv")
    if deliberate_failure:
        train["items"] = 1
        print("Deliberate failure input: all training items set to 1.")
    checks = data_quality_gate(
        train=train,
        imputed=imputed,
        minimum_minority_share=minimum_minority_share,
    )
    model_checks, eta_predictions, cancel_probability = model_gate()
    with (ROOT / "models" / "cancel_threshold.json").open(
        encoding="utf-8"
    ) as file:
        threshold = float(json.load(file)["threshold"])
    output_checks = output_gate(
        eta_predictions, cancel_probability, threshold
    )
    checks.extend(model_checks)
    checks.extend(output_checks)
    for result in checks:
        status = "PASS" if result["passed"] else "FAIL"
        print(f"{status} — {result['name']}: {result['reason']}")
    return checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--deliberate-failure",
        action="store_true",
        help="Set one training feature constant to demonstrate the data gate.",
    )
    parser.add_argument(
        "--minimum-minority-share",
        type=float,
        default=0.05,
        help="Configurable data-quality warning threshold (default: 0.05).",
    )
    arguments = parser.parse_args()
    results = run_gates(
        deliberate_failure=arguments.deliberate_failure,
        minimum_minority_share=arguments.minimum_minority_share,
    )
    return 1 if any(not result["passed"] for result in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
