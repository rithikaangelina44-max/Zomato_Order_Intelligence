"""In-process request counters and privacy-safe prediction logging."""

import json
import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = ROOT / "logs" / "predictions.jsonl"
_LOCK = threading.Lock()
_TOTAL_PREDICTIONS = 0
_TOTAL_ERRORS = 0
_LATENCIES_MS = []
_CANCEL_FLAGS = []


def record_error():
    global _TOTAL_ERRORS
    with _LOCK:
        _TOTAL_ERRORS += 1


def record_prediction(
    endpoint,
    prediction,
    confidence,
    latency_ms,
    model_version,
    cancel_flag=None,
):
    """Append only prediction metadata; never accepts request bodies/IDs."""
    global _TOTAL_PREDICTIONS
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": str(model_version),
        "endpoint": str(endpoint),
        "prediction": prediction,
        "confidence": float(confidence),
        "latency_ms": round(float(latency_ms), 3),
    }
    if set(entry) != {
        "timestamp",
        "model_version",
        "endpoint",
        "prediction",
        "confidence",
        "latency_ms",
    }:
        raise AssertionError("Prediction log schema changed unexpectedly.")
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        _TOTAL_PREDICTIONS += 1
        _LATENCIES_MS.append(float(latency_ms))
        if cancel_flag is not None:
            _CANCEL_FLAGS.append(bool(cancel_flag))
            del _CANCEL_FLAGS[:-100]
        with LOG_PATH.open("a", encoding="utf-8") as file:
            file.write(json.dumps(entry, separators=(",", ":")) + "\n")


def metrics_snapshot():
    with _LOCK:
        latencies = list(_LATENCIES_MS)
        flags = list(_CANCEL_FLAGS)
        return {
            "total_predictions": _TOTAL_PREDICTIONS,
            "total_errors": _TOTAL_ERRORS,
            "cancel_flagged_share_last_100": (
                float(np.mean(flags)) if flags else None
            ),
            "latency_ms": {
                "p50": float(np.percentile(latencies, 50)) if latencies else None,
                "p95": float(np.percentile(latencies, 95)) if latencies else None,
                "p99": float(np.percentile(latencies, 99)) if latencies else None,
            },
        }


def reset_metrics():
    """Reset process metrics for an isolated verification run."""
    global _TOTAL_PREDICTIONS, _TOTAL_ERRORS, _LATENCIES_MS, _CANCEL_FLAGS
    with _LOCK:
        _TOTAL_PREDICTIONS = 0
        _TOTAL_ERRORS = 0
        _LATENCIES_MS = []
        _CANCEL_FLAGS = []
