"""FastAPI deployment service for FraudShield transaction fraud detection."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.predict import FraudPredictor


class TransactionRequest(BaseModel):
    """Input transaction payload matching the raw Credit Card Fraud schema."""

    Time: float = Field(..., ge=0.0, description="Seconds elapsed since the first transaction")
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float = Field(..., ge=0.0, description="Transaction amount")


class PredictionResponse(BaseModel):
    """Fraud detection output returned by POST /predict."""

    prediction: Literal["fraud", "legitimate"]
    fraud_probability: float = Field(..., ge=0.0, le=1.0)
    risk_level: Literal["low", "medium", "high"]


class BatchPredictionRequest(BaseModel):
    """Batch request payload for scoring multiple transactions."""

    transactions: list[TransactionRequest] = Field(..., min_length=1, max_length=1000)


class BatchPredictionResponse(BaseModel):
    """Batch response containing predictions in input order."""

    predictions: list[PredictionResponse]


_predictor: FraudPredictor | None = None


def get_predictor() -> FraudPredictor:
    """Lazily load and cache the FraudPredictor singleton."""
    global _predictor
    if _predictor is None:
        _predictor = FraudPredictor()
    return _predictor


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Preload model artifacts on API startup."""
    get_predictor()
    yield


app = FastAPI(
    title="FraudShield API",
    description="Machine learning REST API for financial transaction fraud detection.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.api_route("/", methods=["GET", "HEAD"])
def root() -> dict[str, object]:
    """Return API overview and discoverable endpoints."""
    predictor = get_predictor()
    return {
        "service": "FraudShield API",
        "version": "1.0.0",
        "status": "ok",
        "model": str(predictor.metadata.get("model_name", "unknown")),
        "optimal_threshold": predictor.optimal_threshold,
        "docs": "/docs",
        "health": "/health",
        "endpoints": {
            "health": "GET /health",
            "predict": "POST /predict",
            "predict_batch": "POST /predict/batch",
        },
    }


@app.get("/health")
def health_check() -> dict[str, str | float]:
    """Return service health and active model metadata."""
    predictor = get_predictor()
    return {
        "status": "ok",
        "model": str(predictor.metadata.get("model_name", "unknown")),
        "optimal_threshold": predictor.optimal_threshold,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_transaction(payload: TransactionRequest) -> PredictionResponse:
    """Classify a single financial transaction as fraud or legitimate."""
    try:
        result = get_predictor().predict_one(payload.model_dump())
        return PredictionResponse(**result)
    except Exception as exc:  # pragma: no cover - defensive runtime boundary
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_transactions_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
    """Classify a batch of financial transactions."""
    try:
        rows = [item.model_dump() for item in payload.transactions]
        results = get_predictor().predict_batch(rows)
        return BatchPredictionResponse(predictions=[PredictionResponse(**r) for r in results])
    except Exception as exc:  # pragma: no cover - defensive runtime boundary
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {exc}") from exc
