"""Reproduce the project without regenerating the provided source datasets."""

import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
STAGES = [
    ("Part A 1/8 — clean and audit raw orders", "scripts/partA_clean.py"),
    ("Part A 2/8 — split and add train-derived outlier flags", "scripts/partA_split.py"),
    ("Part A 3/8 — training-only imputation", "scripts/partA_preprocess.py"),
    ("Part A 4/8 — merge restaurant and customer data", "scripts/partA_merge.py"),
    ("Part A 5/8 — pandas aggregation", "scripts/partA_aggregation.py"),
    ("Part A 6/8 — NumPy/pandas agreement", "scripts/partA_numpy.py"),
    ("Part A 7/8 — EDA and data-quality report", "scripts/partA_eda.py"),
    ("Part A 8/8 — statistical tests", "scripts/partA_statistics.py"),
    ("Part B Stage 1 — ETA regression", "scripts/partB_eta.py"),
    ("Part B Stage 2 — cancellation-risk classification", "scripts/partB_cancel.py"),
    ("Part B Stage 3 — neural challenger", "scripts/partB_neural.py"),
    ("Part C — customer intelligence", "scripts/partC_intelligence.py"),
    ("Part D 1/2 — rebuild local Chroma index", "scripts/partD_build_index.py"),
    ("Part D 2/2 — support assistant evaluation", "scripts/partD.py"),
    ("Part E — gates, drift, fairness and documentation", "scripts/partE.py"),
    ("Part D guardrail regression tests", "tests/test_partd_guardrails.py"),
    ("Final — API checks and 200-request monitoring", "tests/api_checks.py"),
]


MODEL_OUTPUTS = [
    "models/eta_pipeline.joblib",
    "models/eta_metadata.json",
    "models/cancel_pipeline.joblib",
    "models/cancel_threshold.json",
    "models/cancel_mlp.pt",
    "reports/partB_eta_model.md",
    "reports/partB_cancel_risk.md",
    "reports/partB_neural_challenger.md",
    "experiments/experiment_log.csv",
]
MODEL_TRAINING_SCRIPTS = {
    "scripts/partB_eta.py",
    "scripts/partB_cancel.py",
    "scripts/partB_neural.py",
}


def reusable_model_artifacts():
    """Reuse completed training only when its saved data fingerprint matches."""
    if any(not (ROOT / path).is_file() for path in MODEL_OUTPUTS):
        return False, "one or more model outputs are missing"
    train_path = ROOT / "data" / "train.csv"
    if not train_path.is_file():
        return False, "data/train.csv is missing"

    data_version = hashlib.sha256(train_path.read_bytes()).hexdigest()
    with (ROOT / "experiments" / "experiment_log.csv").open(
        newline="", encoding="utf-8"
    ) as file:
        rows = list(csv.DictReader(file))
    final_rows = [row for row in rows if row.get("run_id") == "FINAL"]
    if len(rows) < 12 or len(final_rows) != 1:
        return False, "experiment log is incomplete"
    if any(row.get("data_version") != data_version for row in rows):
        return False, "experiment log data hash does not match the current split"
    if any(not final_rows[0].get(column) for column in (
        "test_rmse", "test_mae", "test_r2"
    )):
        return False, "FINAL experiment row is missing test metrics"

    with (ROOT / "models" / "cancel_threshold.json").open(
        encoding="utf-8"
    ) as file:
        threshold = float(json.load(file)["threshold"])
    if not 0.05 <= threshold <= 0.95:
        return False, "saved cancellation threshold is outside the sweep"
    if any(
        (ROOT / path).stat().st_size >= 25 * 1024 * 1024
        for path in [
            "models/eta_pipeline.joblib",
            "models/cancel_pipeline.joblib",
            "models/cancel_mlp.pt",
        ]
    ):
        return False, "a saved model exceeds 25 MB"
    return True, f"training data SHA-256 matches {data_version}"


def main():
    os.chdir(ROOT)
    environment = os.environ.copy()
    existing_pythonpath = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = (
        str(ROOT)
        if not existing_pythonpath
        else str(ROOT) + os.pathsep + existing_pythonpath
    )
    print("Repository root:", ROOT, flush=True)
    print("Python executable:", sys.executable, flush=True)
    print("Provided raw datasets are reused; the data generator is not run.", flush=True)

    reuse_models = None
    for stage_name, relative_script in STAGES:
        script_path = ROOT / relative_script
        if not script_path.exists():
            print(f"ERROR: required stage script is missing: {relative_script}", file=sys.stderr)
            return 2
        if relative_script == "scripts/partB_eta.py":
            reuse_models, reason = reusable_model_artifacts()
            print(
                "Part B artifact check:",
                "reuse" if reuse_models else "retrain",
                f"({reason})",
                flush=True,
            )
        if relative_script in MODEL_TRAINING_SCRIPTS and reuse_models:
            print(
                f"\n===== {stage_name} — REUSED VERIFIED MODEL OUTPUTS =====",
                flush=True,
            )
            continue
        print(f"\n===== {stage_name} =====", flush=True)
        stage_environment = environment.copy()
        if relative_script in {
            "scripts/partD.py",
            "tests/test_partd_guardrails.py",
            "tests/api_checks.py",
        }:
            stage_environment["SUPPORT_LLM_BACKEND"] = "stub"
        try:
            subprocess.run(
                [sys.executable, str(script_path)],
                cwd=ROOT,
                env=stage_environment,
                check=True,
            )
        except subprocess.CalledProcessError as error:
            print(
                f"ERROR: stage '{stage_name}' failed with exit code "
                f"{error.returncode}; stopping the workflow.",
                file=sys.stderr,
                flush=True,
            )
            return error.returncode or 1
    print("\nAll workflow stages completed successfully.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
