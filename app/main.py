"""FastAPI application for ETA, cancellation risk and policy support."""

import hashlib
import json
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from guardrails.input_guard import check_input
from guardrails.output_guard import guard_output
from mlops.monitoring import record_error, record_prediction
from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from src.support_assistant import REFUSAL, answer


ROOT = Path(__file__).resolve().parents[1]


class OrderRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    order_id: Optional[int] = None
    customer_id: Optional[int] = None
    restaurant_id: int = Field(ge=1)
    order_ts: datetime
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    distance_km: Optional[float] = Field(default=None, ge=0)
    rider_load: Optional[float] = Field(default=None, ge=0)
    promo_used: int = Field(ge=0, le=1)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: str


class SupportAskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:12]


def _order_frame(request_body):
    return pd.DataFrame([request_body.model_dump(mode="python")])


@asynccontextmanager
async def lifespan(application):
    eta_path = ROOT / "models" / "eta_pipeline.joblib"
    cancel_path = ROOT / "models" / "cancel_pipeline.joblib"
    threshold_path = ROOT / "models" / "cancel_threshold.json"
    metadata_path = ROOT / "models" / "eta_metadata.json"
    required = [eta_path, cancel_path, threshold_path]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Required trained model artifacts are missing: "
            + ", ".join(missing)
        )
    application.state.eta_pipeline = joblib.load(eta_path)
    application.state.cancel_pipeline = joblib.load(cancel_path)
    with threshold_path.open(encoding="utf-8") as file:
        application.state.cancel_threshold = float(
            json.load(file)["threshold"]
        )
    eta_metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.exists() else {}
    )
    training_mean = float(eta_metadata.get("training_mean_minutes", 1.0))
    validation_rmse = float(eta_metadata.get("validation_rmse", training_mean))
    application.state.eta_confidence = max(
        0.0, min(1.0, 1 - validation_rmse / max(training_mean, 1e-9))
    )
    application.state.eta_version = _sha256(eta_path)
    application.state.cancel_version = _sha256(cancel_path)
    yield


app = FastAPI(
    title="Zomato Order Intelligence Platform",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def count_http_errors(request: Request, call_next):
    response = await call_next(request)
    if response.status_code >= 400:
        record_error()
    return response


@app.get("/")
def welcome():
    return {"message": "Zomato Order Intelligence API"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info(request: Request):
    return {
        "models": {
            "eta": {
                "name": "saved ETA regression pipeline",
                "version": request.app.state.eta_version,
                "features": NUMERIC_FEATURES + CATEGORICAL_FEATURES,
            },
            "cancel_risk": {
                "name": "saved cancellation classifier pipeline",
                "version": request.app.state.cancel_version,
                "features": NUMERIC_FEATURES + CATEGORICAL_FEATURES,
                "threshold": request.app.state.cancel_threshold,
            },
        }
    }


@app.post("/predict/eta")
def predict_eta(body: OrderRequest, request: Request):
    started = time.perf_counter()
    prediction = float(
        request.app.state.eta_pipeline.predict(_order_frame(body))[0]
    )
    latency_ms = (time.perf_counter() - started) * 1000
    record_prediction(
        endpoint="/predict/eta",
        prediction={"eta_minutes": prediction},
        confidence=request.app.state.eta_confidence,
        latency_ms=latency_ms,
        model_version=request.app.state.eta_version,
    )
    return {
        "eta_minutes": prediction,
        "model_version": request.app.state.eta_version,
    }


@app.post("/predict/cancel-risk")
def predict_cancel_risk(body: OrderRequest, request: Request):
    started = time.perf_counter()
    probability = float(
        request.app.state.cancel_pipeline.predict_proba(
            _order_frame(body)
        )[0, 1]
    )
    threshold = request.app.state.cancel_threshold
    flag = bool(probability >= threshold)
    latency_ms = (time.perf_counter() - started) * 1000
    record_prediction(
        endpoint="/predict/cancel-risk",
        prediction={"cancel_probability": probability, "flag": flag},
        confidence=max(probability, 1 - probability),
        latency_ms=latency_ms,
        model_version=request.app.state.cancel_version,
        cancel_flag=flag,
    )
    return {
        "cancel_probability": probability,
        "flag": flag,
        "threshold": threshold,
        "model_version": request.app.state.cancel_version,
    }


@app.post("/support/ask")
def support_ask(body: SupportAskRequest, request: Request):
    started = time.perf_counter()
    input_decision = check_input(body.question)
    if input_decision["blocked"]:
        result = {
            "answer": REFUSAL,
            "refused": True,
            "sources": [],
            "similarity": 0.0,
        }
        threshold_blocked = True
    else:
        try:
            result = answer(body.question)
            threshold_blocked = result["refused"]
        except FileNotFoundError:
            result = {
                "answer": REFUSAL,
                "refused": True,
                "sources": [],
                "similarity": 0.0,
            }
            threshold_blocked = True
    guarded_answer = guard_output(result["answer"])
    output_changed = guarded_answer != result["answer"]
    latency_ms = (time.perf_counter() - started) * 1000
    record_prediction(
        endpoint="/support/ask",
        prediction={"refused": bool(result["refused"])},
        confidence=max(0.0, min(1.0, float(result["similarity"]))),
        latency_ms=latency_ms,
        model_version="support-local-v1",
    )
    return {
        "answer": guarded_answer,
        "refused": bool(result["refused"]),
        "sources": result["sources"],
        "guardrail_decisions": {
            "input": input_decision,
            "similarity": float(result["similarity"]),
            "threshold_blocked": bool(threshold_blocked),
            "output_changed": output_changed,
        },
    }
