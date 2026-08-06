"""
app.py

Minimal FastAPI service exposing the trained churn model.

    uvicorn app:app --reload --port 8000

Endpoints:
    GET  /health        -- liveness check
    GET  /model-info     -- model version + metadata
    POST /predict         -- churn prediction for one customer

IMPORTANT (skew prevention, consistent with earlier design):
  - Feature engineering here calls feature_lib.compute_all_features(), the
    SAME module used by the offline batch ingestion pipeline. This endpoint
    does not reimplement any feature logic.
  - The loaded model artifact (production_model.joblib) bundles its fitted
    preprocessing (imputer/scaler/one-hot encoder) alongside the classifier,
    so this file also does not reimplement scaling/encoding -- it hands the
    model a raw feature DataFrame and lets the serialized pipeline transform
    it exactly as it did at training time.
"""

import json
import os
import statistics
import time
from collections import deque
from datetime import datetime, timezone

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from feature_lib import compute_all_features

MODELS_DIR = "models"
MODEL_PATH = os.path.join(MODELS_DIR, "production_model.joblib")
METADATA_PATH = os.path.join(MODELS_DIR, "model_metadata.json")

# Rolling window of the last N request latencies/statuses, kept in memory.
# This is the online-monitoring analogue of a real StatsD/Prometheus client --
# intentionally simple (no external dependency) but gives real p95/p99 and
# error-rate numbers computed from actual traffic, not a static benchmark.
METRICS_WINDOW_SIZE = 1000
_recent_latencies_ms: deque = deque(maxlen=METRICS_WINDOW_SIZE)
_recent_statuses: deque = deque(maxlen=METRICS_WINDOW_SIZE)
_total_requests = 0
_total_errors = 0
_started_at = None

app = FastAPI(title="Telco Churn Prediction API", version="1.0")

_model = None
_metadata = None


@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    """
    Times every request and records latency + status code into the rolling
    window, regardless of which endpoint was hit. This is what /metrics
    reports on -- real traffic, not a synthetic benchmark run.
    """
    global _total_requests, _total_errors
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    _recent_latencies_ms.append(elapsed_ms)
    _recent_statuses.append(response.status_code)
    _total_requests += 1
    if response.status_code >= 500:
        _total_errors += 1

    response.headers["X-Response-Time-Ms"] = f"{elapsed_ms:.2f}"
    return response


@app.on_event("startup")
def load_model():
    global _model, _metadata, _started_at
    _model = joblib.load(MODEL_PATH)
    with open(METADATA_PATH) as f:
        _metadata = json.load(f)
    _started_at = datetime.now(timezone.utc)


class CustomerRequest(BaseModel):
    customerID: str = Field(..., description="Unique customer identifier (for logging/tracing only)")
    gender: str
    SeniorCitizen: int = Field(..., ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(..., ge=0)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float | None = None  # None allowed for brand-new customers not yet billed

    class Config:
        json_schema_extra = {
            "example": {
                "customerID": "7590-VHVEG",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 1,
                "PhoneService": "No",
                "MultipleLines": "No phone service",
                "InternetService": "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 29.85,
                "TotalCharges": 29.85,
            }
        }


class PredictionResponse(BaseModel):
    customerID: str
    churn_probability: float
    churn_prediction: bool
    risk_tier: str
    model_version: str


def build_model_input(request: CustomerRequest) -> pd.DataFrame:
    """
    Shared feature assembly: raw request fields + engineered features from
    feature_lib, arranged into the exact column set the model pipeline
    expects (see model_metadata.json numeric_features / categorical_features).
    """
    raw = request.model_dump()
    engineered = compute_all_features(raw)

    row = {**raw, **engineered}
    feature_columns = _metadata["numeric_features"] + _metadata["categorical_features"]
    return pd.DataFrame([{col: row[col] for col in feature_columns}])


def risk_tier(probability: float) -> str:
    if probability >= 0.60:
        return "high"
    elif probability >= 0.30:
        return "medium"
    return "low"


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _model is not None}


@app.get("/model-info")
def model_info():
    return _metadata


def _percentile(values, pct):
    if not values:
        return None
    values = sorted(values)
    k = (len(values) - 1) * (pct / 100)
    f, c = int(k), min(int(k) + 1, len(values) - 1)
    if f == c:
        return values[f]
    return values[f] + (values[c] - values[f]) * (k - f)


@app.get("/metrics")
def metrics():
    """
    Live operational metrics computed from actual recent traffic (rolling
    window of the last METRICS_WINDOW_SIZE requests), for the Infra
    dashboard described in monitoring_plan.md. Intentionally plain JSON
    here rather than Prometheus text format, to keep this dependency-free;
    swapping to `prometheus_client` for a real `/metrics` scrape endpoint
    is a drop-in change if this were wired into real infrastructure.
    """
    latencies = list(_recent_latencies_ms)
    statuses = list(_recent_statuses)
    window_n = len(statuses)
    window_errors = sum(1 for s in statuses if s >= 500)
    window_client_errors = sum(1 for s in statuses if 400 <= s < 500)

    uptime_sec = (datetime.now(timezone.utc) - _started_at).total_seconds() if _started_at else None

    return {
        "uptime_sec": round(uptime_sec, 1) if uptime_sec is not None else None,
        "total_requests_since_start": _total_requests,
        "total_server_errors_since_start": _total_errors,
        "rolling_window_size": window_n,
        "latency_ms": {
            "avg": round(statistics.mean(latencies), 2) if latencies else None,
            "p50": round(_percentile(latencies, 50), 2) if latencies else None,
            "p95": round(_percentile(latencies, 95), 2) if latencies else None,
            "p99": round(_percentile(latencies, 99), 2) if latencies else None,
            "max": round(max(latencies), 2) if latencies else None,
        },
        "error_rate_window": {
            "server_error_rate": round(window_errors / window_n, 4) if window_n else None,
            "client_error_rate": round(window_client_errors / window_n, 4) if window_n else None,
        },
        "model_version": _metadata["model_version"] if _metadata else None,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(request: CustomerRequest):
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        x = build_model_input(request)
        probability = float(_model.predict_proba(x)[0, 1])
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to score request: {e}")

    return PredictionResponse(
        customerID=request.customerID,
        churn_probability=round(probability, 4),
        churn_prediction=probability >= 0.5,
        risk_tier=risk_tier(probability),
        model_version=_metadata["model_version"],
    )
