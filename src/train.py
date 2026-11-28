"""Model training, leak-free Stratified K-Fold CV, and model comparison pipeline for FraudShield."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import time
from typing import Any

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.preprocess import (
    DEFAULT_DATA_PATH,
    FraudFeatureEngineer,
    load_raw_data,
    remove_duplicates,
    split_train_test,
)

MODELS_DIR: Path = Path(__file__).resolve().parents[1] / "models"


def get_tuning_search_space(model_name: str) -> list[dict[str, list[Any]]] | dict[str, list[Any]]:
    """Return the Phase 4 hyperparameter search grid for the winning Phase 3 model."""
    grids: dict[str, list[dict[str, list[Any]]] | dict[str, list[Any]]] = {
        "Logistic Regression": {
            "model__C": [0.01, 0.1, 1.0, 10.0],
            "model__penalty": ["l2"],
            "model__solver": ["lbfgs", "saga"],
        },
        "Random Forest": [
            {
                "model__n_estimators": [100, 150],
                "model__max_depth": [20, None],
                "model__min_samples_split": [2, 5],
                "model__min_samples_leaf": [1],
            },
            {
                "model__n_estimators": [150],
                "model__max_depth": [20, None],
                "model__min_samples_split": [2],
                "model__min_samples_leaf": [2],
            },
        ],
        "XGBoost": {
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [4, 6, 8],
            "model__learning_rate": [0.05, 0.1, 0.2],
            "model__subsample": [0.8, 1.0],
            "model__colsample_bytree": [0.8, 1.0],
        },
    }
    if model_name not in grids:
        raise ValueError(f"Unsupported model for tuning: {model_name}")
    return grids[model_name]


def get_candidate_models(random_state: int = 42) -> dict[str, BaseEstimator]:
    """Return the three Phase 3 candidate classifiers with reproducible seeds."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            solver="lbfgs",
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            n_jobs=-1,
            random_state=random_state,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=100,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=random_state,
        ),
    }


def build_training_pipeline(
    estimator: BaseEstimator,
    random_state: int = 42,
    cap_amount_quantile: float | None = 0.999,
    memory: str | Path | joblib.Memory | None = None,
) -> ImbPipeline:
    """Build a leak-free pipeline: FeatureEngineer -> StandardScaler -> SMOTE -> Classifier."""
    return ImbPipeline(
        steps=[
            ("feature_engineer", FraudFeatureEngineer(cap_amount_quantile=cap_amount_quantile)),
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=random_state)),
            ("model", clone(estimator)),
        ],
        memory=memory,
    )


def evaluate_predictions(y_true: pd.Series | np.ndarray, y_proba: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Compute imbalance-aware classification metrics from true labels and positive probabilities."""
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
    }


def compare_models(
    X_train_raw: pd.DataFrame,
    y_train: pd.Series,
    X_test_raw: pd.DataFrame,
    y_test: pd.Series,
    models: dict[str, BaseEstimator] | None = None,
    n_splits: int = 5,
    random_state: int = 42,
    cap_amount_quantile: float | None = 0.999,
) -> tuple[pd.DataFrame, dict[str, ImbPipeline]]:
    """Run 5-fold Stratified CV (with in-fold SMOTE) and full-train test evaluation for all models."""
    candidates = models or get_candidate_models(random_state=random_state)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scoring = {
        "f1": "f1",
        "roc_auc": "roc_auc",
        "precision": "precision",
        "recall": "recall",
        "pr_auc": "average_precision",
    }

    rows: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, ImbPipeline] = {}

    for name, estimator in candidates.items():
        t0 = time.perf_counter()
        pipeline = build_training_pipeline(
            estimator,
            random_state=random_state,
            cap_amount_quantile=cap_amount_quantile,
        )
        cv_results = cross_validate(
            pipeline,
            X_train_raw,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            return_train_score=False,
        )

        # Fit on the full training split to obtain held-out test metrics
        fitted = clone(pipeline)
        fitted.fit(X_train_raw, y_train)
        test_proba = fitted.predict_proba(X_test_raw)[:, 1]
        test_metrics = evaluate_predictions(y_test, test_proba, threshold=0.5)
        elapsed_sec = time.perf_counter() - t0

        fitted_pipelines[name] = fitted
        rows.append(
            {
                "Model": name,
                "CV F1 (Mean)": float(np.mean(cv_results["test_f1"])),
                "CV F1 (Std)": float(np.std(cv_results["test_f1"])),
                "CV ROC-AUC (Mean)": float(np.mean(cv_results["test_roc_auc"])),
                "CV Precision (Mean)": float(np.mean(cv_results["test_precision"])),
                "CV Recall (Mean)": float(np.mean(cv_results["test_recall"])),
                "CV PR-AUC (Mean)": float(np.mean(cv_results["test_pr_auc"])),
                "Test Precision": test_metrics["precision"],
                "Test Recall": test_metrics["recall"],
                "Test F1": test_metrics["f1"],
                "Test ROC-AUC": test_metrics["roc_auc"],
                "Test PR-AUC": test_metrics["pr_auc"],
                "Fit+CV Time (s)": round(elapsed_sec, 2),
            }
        )

    comparison_df = pd.DataFrame(rows).sort_values(
        by=["CV F1 (Mean)", "Test F1"],
        ascending=False,
    ).reset_index(drop=True)
    return comparison_df, fitted_pipelines


def run_phase3_comparison(
    data_path: str | Path = DEFAULT_DATA_PATH,
    models_dir: str | Path = MODELS_DIR,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, str, dict[str, ImbPipeline]]:
    """Execute Phase 3 comparison end-to-end and persist comparison results and baseline winner."""
    raw_df = load_raw_data(data_path)
    clean_df, _ = remove_duplicates(raw_df)
    X_train_raw, X_test_raw, y_train, y_test = split_train_test(
        clean_df,
        test_size=0.2,
        random_state=random_state,
    )

    comparison_df, fitted_pipelines = compare_models(
        X_train_raw,
        y_train,
        X_test_raw,
        y_test,
        n_splits=n_splits,
        random_state=random_state,
    )

    best_model_name = str(comparison_df.loc[0, "Model"])
    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(out_dir / "model_comparison.csv", index=False)
    joblib.dump(fitted_pipelines[best_model_name], out_dir / "phase3_best_baseline.joblib")

    summary = {
        "best_model_name": best_model_name,
        "selection_metric": "CV F1 (Mean)",
        "cv_f1": float(comparison_df.loc[0, "CV F1 (Mean)"]),
        "cv_roc_auc": float(comparison_df.loc[0, "CV ROC-AUC (Mean)"]),
        "test_f1": float(comparison_df.loc[0, "Test F1"]),
        "test_roc_auc": float(comparison_df.loc[0, "Test ROC-AUC"]),
    }
    with open(out_dir / "phase3_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return comparison_df, best_model_name, fitted_pipelines


def run_phase4_tuning(
    data_path: str | Path = DEFAULT_DATA_PATH,
    models_dir: str | Path = MODELS_DIR,
    model_name: str | None = None,
    n_splits: int = 5,
    random_state: int = 42,
    n_iter_xgb: int = 16,
) -> dict[str, Any]:
    """Tune the Phase 3 winning model using 5-fold Stratified CV (scoring='f1') and persist best_model.joblib."""
    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_path = out_dir / "phase3_summary.json"
    if model_name is None:
        if not summary_path.exists():
            raise FileNotFoundError("phase3_summary.json not found; run Phase 3 or pass model_name explicitly.")
        phase3_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        model_name = str(phase3_summary["best_model_name"])
    else:
        phase3_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    raw_df = load_raw_data(data_path)
    clean_df, _ = remove_duplicates(raw_df)
    X_train_raw, X_test_raw, y_train, y_test = split_train_test(
        clean_df,
        test_size=0.2,
        random_state=random_state,
    )

    candidates = get_candidate_models(random_state=random_state)
    if model_name not in candidates:
        raise ValueError(f"Unknown model_name={model_name!r}. Choose from {list(candidates)}")

    cache_dir = out_dir / ".pipeline_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    pipeline = build_training_pipeline(
        candidates[model_name],
        random_state=random_state,
        memory=joblib.Memory(location=cache_dir, verbose=0),
    )

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    search_space = get_tuning_search_space(model_name)

    t0 = time.perf_counter()
    if model_name == "XGBoost":
        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=search_space,
            n_iter=n_iter_xgb,
            scoring="f1",
            cv=cv,
            n_jobs=1,
            refit=True,
            random_state=random_state,
            verbose=1,
        )
    else:
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=search_space,
            scoring="f1",
            cv=cv,
            n_jobs=1,
            refit=True,
            verbose=1,
        )

    search.fit(X_train_raw, y_train)
    elapsed_sec = time.perf_counter() - t0
    shutil.rmtree(cache_dir, ignore_errors=True)

    # Rebuild an uncached pipeline copy for clean serialization
    best_pipeline = build_training_pipeline(
        candidates[model_name],
        random_state=random_state,
        memory=None,
    )
    best_pipeline.set_params(**search.best_params_)
    best_pipeline.fit(X_train_raw, y_train)

    test_proba = best_pipeline.predict_proba(X_test_raw)[:, 1]
    tuned_test_metrics = evaluate_predictions(y_test, test_proba, threshold=0.5)

    cv_results_df = pd.DataFrame(search.cv_results_).sort_values("rank_test_score").reset_index(drop=True)
    cv_results_df.to_csv(out_dir / "phase4_tuning_results.csv", index=False)

    joblib.dump(best_pipeline, out_dir / "best_model.joblib")

    baseline_cv_f1 = float(phase3_summary.get("cv_f1", 0.0))
    baseline_test_f1 = float(phase3_summary.get("test_f1", 0.0))
    best_cv_f1 = float(search.best_score_)

    tuning_summary = {
        "model_name": model_name,
        "search_method": "RandomizedSearchCV" if model_name == "XGBoost" else "GridSearchCV",
        "n_candidates": int(len(cv_results_df)),
        "cv_folds": n_splits,
        "scoring": "f1",
        "best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
        "baseline_cv_f1": baseline_cv_f1,
        "tuned_cv_f1": best_cv_f1,
        "cv_f1_delta": best_cv_f1 - baseline_cv_f1,
        "baseline_test_f1": baseline_test_f1,
        "tuned_test_metrics": tuned_test_metrics,
        "test_f1_delta": float(tuned_test_metrics["f1"]) - baseline_test_f1,
        "tuning_time_sec": round(elapsed_sec, 2),
    }
    with open(out_dir / "phase4_tuning_summary.json", "w", encoding="utf-8") as f:
        json.dump(tuning_summary, f, indent=2)

    return {
        "summary": tuning_summary,
        "cv_results": cv_results_df,
        "best_pipeline": best_pipeline,
    }


def compute_oof_probabilities(
    pipeline: ImbPipeline,
    X_train_raw: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
    random_state: int = 42,
) -> np.ndarray:
    """Compute leak-free out-of-fold positive-class probabilities on the training set."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_proba = cross_val_predict(
        clone(pipeline),
        X_train_raw,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]
    return oof_proba


def find_optimal_threshold(
    y_true: pd.Series | np.ndarray,
    y_proba: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> tuple[float, pd.DataFrame]:
    """Sweep probability thresholds and select the threshold maximizing F1 score."""
    grid = thresholds if thresholds is not None else np.round(np.arange(0.01, 1.00, 0.01), 2)
    records: list[dict[str, float]] = []
    for t in grid:
        y_pred = (y_proba >= t).astype(int)
        records.append(
            {
                "threshold": float(t),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            }
        )
    sweep_df = pd.DataFrame(records)
    best_idx = int(sweep_df["f1"].idxmax())
    optimal_threshold = float(sweep_df.loc[best_idx, "threshold"])
    return optimal_threshold, sweep_df


if __name__ == "__main__":
    df_comp, winner, _ = run_phase3_comparison()
    print(f"Winning Phase 3 model (by F1): {winner}")
    print(df_comp.to_string(index=False))
