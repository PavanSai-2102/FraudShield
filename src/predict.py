"""Reusable inference and risk-scoring utilities for FraudShield."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import pandas as pd

from src.preprocess import BASE_FEATURE_COLUMNS

MODELS_DIR: Path = Path(__file__).resolve().parents[1] / "models"
DEFAULT_MODEL_PATH: Path = MODELS_DIR / "best_model.joblib"
DEFAULT_METADATA_PATH: Path = MODELS_DIR / "metadata.json"


class FraudPredictor:
    """Loads the trained FraudShield pipeline and metadata to score transactions."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        metadata_path: str | Path = DEFAULT_METADATA_PATH,
    ) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)

        if not self.model_path.exists():
            raise FileNotFoundError(f"Model artifact not found at {self.model_path}")
        if not self.metadata_path.exists():
            raise FileNotFoundError(f"Metadata file not found at {self.metadata_path}")

        self.pipeline = joblib.load(self.model_path)
        self.metadata: dict[str, Any] = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        self.optimal_threshold: float = float(self.metadata.get("optimal_threshold", 0.5))
        risk_cfg = self.metadata.get("risk_thresholds", {})
        self.high_risk_threshold: float = float(risk_cfg.get("high", 0.70))
        self.medium_risk_threshold: float = float(risk_cfg.get("medium", 0.30))

    def _classify_risk(self, probability: float) -> str:
        if probability >= self.high_risk_threshold:
            return "high"
        if probability >= self.medium_risk_threshold:
            return "medium"
        return "low"

    def _format_result(self, probability: float) -> dict[str, Any]:
        prob = round(float(probability), 4)
        prediction = "fraud" if float(probability) >= self.optimal_threshold else "legitimate"
        return {
            "prediction": prediction,
            "fraud_probability": prob,
            "risk_level": self._classify_risk(float(probability)),
        }

    def predict_batch(self, transactions: Sequence[Mapping[str, float]]) -> list[dict[str, Any]]:
        """Score a batch of transaction dictionaries using the saved pipeline."""
        if not transactions:
            return []
        df = pd.DataFrame(transactions)[BASE_FEATURE_COLUMNS]
        probabilities = self.pipeline.predict_proba(df)[:, 1]
        return [self._format_result(prob) for prob in probabilities]

    def predict_one(self, transaction: Mapping[str, float]) -> dict[str, Any]:
        """Score a single transaction dictionary."""
        return self.predict_batch([transaction])[0]
