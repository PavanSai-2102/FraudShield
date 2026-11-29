"""Reusable data cleaning, outlier analysis, feature engineering, scaling, and SMOTE utilities for FraudShield."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from imblearn.over_sampling import SMOTE
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_FEATURE_COLUMNS: list[str] = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET_COLUMN: str = "Class"
DEFAULT_DATA_PATH: Path = Path(__file__).resolve().parents[1] / "data" / "creditcard.csv"


@dataclass(frozen=True)
class DeduplicationReport:
    """Summary of exact duplicate removal prior to train/test splitting."""

    rows_before: int
    rows_after: int
    duplicates_removed: int
    duplicates_by_class: dict[int, int]


def load_raw_data(data_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the raw credit card transaction dataset and validate required columns."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path.resolve()}")

    df = pd.read_csv(path)
    expected_cols = set(BASE_FEATURE_COLUMNS + [TARGET_COLUMN])
    missing_cols = expected_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing expected columns: {sorted(missing_cols)}")
    return df


def remove_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, DeduplicationReport]:
    """Remove exact duplicate rows before splitting to prevent train/test leakage."""
    dup_mask = df.duplicated(keep="first")
    dup_by_class = {
        int(k): int(v)
        for k, v in df.loc[dup_mask, TARGET_COLUMN].value_counts().sort_index().items()
    }
    cleaned = df.loc[~dup_mask].reset_index(drop=True)
    report = DeduplicationReport(
        rows_before=len(df),
        rows_after=len(cleaned),
        duplicates_removed=int(dup_mask.sum()),
        duplicates_by_class=dup_by_class,
    )
    return cleaned, report


def analyze_outliers(df: pd.DataFrame, columns: list[str], z_threshold: float = 3.0) -> pd.DataFrame:
    """Compute IQR and Z-score outlier counts overall and within the fraud class."""
    records: list[dict[str, Any]] = []
    fraud_mask = df[TARGET_COLUMN] == 1 if TARGET_COLUMN in df.columns else pd.Series(False, index=df.index)
    n_fraud = int(fraud_mask.sum())

    for col in columns:
        series = df[col]
        q1, q3 = float(series.quantile(0.25)), float(series.quantile(0.75))
        iqr = q3 - q1
        iqr_low, iqr_high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        iqr_out = (series < iqr_low) | (series > iqr_high)

        std = float(series.std(ddof=0))
        mean = float(series.mean())
        z_out = ((series - mean).abs() / std > z_threshold) if std > 0 else pd.Series(False, index=df.index)

        records.append(
            {
                "feature": col,
                "iqr_outliers": int(iqr_out.sum()),
                "iqr_outlier_pct": round(float(iqr_out.mean() * 100), 2),
                "fraud_iqr_outliers": int((iqr_out & fraud_mask).sum()) if n_fraud else 0,
                "fraud_iqr_pct": round(float((iqr_out & fraud_mask).sum() / n_fraud * 100), 2) if n_fraud else 0.0,
                "z_outliers": int(z_out.sum()),
                "z_outlier_pct": round(float(z_out.mean() * 100), 2),
            }
        )
    return pd.DataFrame(records)


class FraudFeatureEngineer(BaseEstimator, TransformerMixin):
    """Leak-free scikit-learn transformer for imputation, outlier capping, and feature engineering."""

    def __init__(self, cap_amount_quantile: float | None = 0.999) -> None:
        self.cap_amount_quantile = cap_amount_quantile

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "FraudFeatureEngineer":
        """Learn imputation medians, training Amount statistics, and optional upper cap from training data."""
        X_df = self._ensure_dataframe(X)
        self.feature_names_in_ = list(BASE_FEATURE_COLUMNS)
        self.medians_: dict[str, float] = {
            col: float(X_df[col].median()) for col in BASE_FEATURE_COLUMNS
        }

        imputed_amount = X_df["Amount"].fillna(self.medians_["Amount"]).clip(lower=0.0)
        if self.cap_amount_quantile is not None:
            self.amount_cap_: float | None = float(imputed_amount.quantile(self.cap_amount_quantile))
            capped_amount = imputed_amount.clip(upper=self.amount_cap_)
        else:
            self.amount_cap_ = None
            capped_amount = imputed_amount

        mean_amt = float(capped_amount.mean())
        self.train_mean_amount_: float = mean_amt if mean_amt > 0 else 1.0
        self.train_p95_amount_: float = float(capped_amount.quantile(0.95))
        self.feature_names_out_: list[str] = BASE_FEATURE_COLUMNS + [
            "log_amount",
            "amount_to_mean_ratio",
            "high_amount_flag",
            "hour_of_day",
            "hour_sin",
            "hour_cos",
            "v14_x_v17",
            "v12_x_v14",
            "log_amount_x_v14",
        ]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply learned imputation, Amount capping, and domain/interaction feature engineering."""
        if not hasattr(self, "medians_"):
            raise RuntimeError("FraudFeatureEngineer must be fitted before calling transform.")

        X_df = self._ensure_dataframe(X)[BASE_FEATURE_COLUMNS].copy()
        for col, med in self.medians_.items():
            if X_df[col].isnull().any():
                X_df[col] = X_df[col].fillna(med)

        amount = X_df["Amount"].clip(lower=0.0)
        if self.amount_cap_ is not None:
            amount = amount.clip(upper=self.amount_cap_)
        X_df["Amount"] = amount

        log_amount = np.log1p(amount)
        hour_of_day = (X_df["Time"] / 3600.0) % 24.0
        angle = 2.0 * np.pi * hour_of_day / 24.0

        X_df["log_amount"] = log_amount
        X_df["amount_to_mean_ratio"] = amount / self.train_mean_amount_
        X_df["high_amount_flag"] = (amount > self.train_p95_amount_).astype(np.float64)
        X_df["hour_of_day"] = hour_of_day
        X_df["hour_sin"] = np.sin(angle)
        X_df["hour_cos"] = np.cos(angle)
        X_df["v14_x_v17"] = X_df["V14"] * X_df["V17"]
        X_df["v12_x_v14"] = X_df["V12"] * X_df["V14"]
        X_df["log_amount_x_v14"] = log_amount * X_df["V14"]

        return X_df[self.feature_names_out_]

    @staticmethod
    def _ensure_dataframe(X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        return pd.DataFrame(X, columns=BASE_FEATURE_COLUMNS)


class FeatureSubsetSelector(BaseEstimator, TransformerMixin):
    """Selects a fixed subset of named columns from an engineered DataFrame."""

    def __init__(self, selected_features: list[str]) -> None:
        self.selected_features = selected_features

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "FeatureSubsetSelector":
        missing = [col for col in self.selected_features if col not in X.columns]
        if missing:
            raise ValueError(f"Missing selected features: {missing}")
        self.feature_names_out_ = list(self.selected_features)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.selected_features]


def split_train_test(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform stratified 80/20 train/test split on base features and target."""
    X = df[BASE_FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(int).copy()
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)


def fit_transform_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    cap_amount_quantile: float | None = 0.999,
) -> tuple[pd.DataFrame, pd.DataFrame, FraudFeatureEngineer, StandardScaler]:
    """Fit feature engineering and StandardScaler strictly on X_train, then transform train and test."""
    engineer = FraudFeatureEngineer(cap_amount_quantile=cap_amount_quantile)
    X_train_fe = engineer.fit_transform(X_train)
    X_test_fe = engineer.transform(X_test)

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train_fe),
        columns=engineer.feature_names_out_,
        index=X_train_fe.index,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test_fe),
        columns=engineer.feature_names_out_,
        index=X_test_fe.index,
    )
    return X_train_scaled, X_test_scaled, engineer, scaler


def apply_smote(
    X_train_scaled: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """Apply SMOTE strictly to the scaled training split (never to validation or test sets)."""
    smote = SMOTE(random_state=random_state)
    X_res, y_res = smote.fit_resample(X_train_scaled, y_train)
    X_res_df = pd.DataFrame(X_res, columns=X_train_scaled.columns)
    y_res_s = pd.Series(y_res, name=TARGET_COLUMN)
    return X_res_df, y_res_s


def prepare_datasets(
    data_path: str | Path = DEFAULT_DATA_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
    cap_amount_quantile: float | None = 0.999,
) -> dict[str, Any]:
    """End-to-end Phase 2 data preparation returning splits, fitted transformers, and audit info."""
    raw_df = load_raw_data(data_path)
    missing_total = int(raw_df.isnull().sum().sum())
    clean_df, dedup_report = remove_duplicates(raw_df)

    X_train_raw, X_test_raw, y_train, y_test = split_train_test(
        clean_df,
        test_size=test_size,
        random_state=random_state,
    )
    X_train_scaled, X_test_scaled, engineer, scaler = fit_transform_features(
        X_train_raw,
        X_test_raw,
        cap_amount_quantile=cap_amount_quantile,
    )
    X_train_smote, y_train_smote = apply_smote(X_train_scaled, y_train, random_state=random_state)

    return {
        "missing_total": missing_total,
        "dedup_report": dedup_report,
        "X_train_raw": X_train_raw,
        "X_test_raw": X_test_raw,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_scaled": X_train_scaled,
        "X_test_scaled": X_test_scaled,
        "X_train_smote": X_train_smote,
        "y_train_smote": y_train_smote,
        "feature_engineer": engineer,
        "scaler": scaler,
    }
