"""Two-level Stacking Ensemble (`StackedEnsemble`) and simple ensemble baselines for Phase 11."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from src.train import evaluate_predictions, find_optimal_threshold


class StackedEnsemble:
    """Manual two-level stacking ensemble combining base model probabilities with Logistic Regression.

    Supports both pure probability stacking (`passthrough=False`) and feature passthrough (`passthrough=True`).
    """

    def __init__(
        self,
        meta_c: float = 1.0,
        passthrough: bool = False,
        random_state: int = 42,
    ) -> None:
        self.meta_c = meta_c
        self.passthrough = passthrough
        self.random_state = random_state
        self.meta_learner = LogisticRegression(
            C=meta_c,
            max_iter=1000,
            solver="lbfgs",
            random_state=random_state,
        )
        self.feature_scaler: StandardScaler | None = StandardScaler() if passthrough else None
        self.optimal_threshold: float = 0.5

    def _build_meta_matrix(
        self,
        prob_matrix: np.ndarray,
        X_features: np.ndarray | pd.DataFrame | None = None,
        fit_scaler: bool = False,
    ) -> np.ndarray:
        probs = np.asarray(prob_matrix, dtype=np.float64)
        if not self.passthrough:
            return probs
        if X_features is None:
            raise ValueError("X_features must be provided when passthrough=True.")
        X_arr = X_features.to_numpy(dtype=np.float64) if isinstance(X_features, pd.DataFrame) else np.asarray(X_features, dtype=np.float64)
        assert self.feature_scaler is not None
        X_sc = self.feature_scaler.fit_transform(X_arr) if fit_scaler else self.feature_scaler.transform(X_arr)
        return np.hstack([probs, X_sc])

    def fit(
        self,
        oof_prob_matrix: np.ndarray,
        y_train: np.ndarray | pd.Series,
        X_train_features: np.ndarray | pd.DataFrame | None = None,
        n_splits: int = 5,
    ) -> "StackedEnsemble":
        """Fit meta-learner on base OOF probabilities and tune meta-threshold via internal OOF CV."""
        y_arr = np.asarray(y_train, dtype=int)
        X_meta = self._build_meta_matrix(oof_prob_matrix, X_train_features, fit_scaler=True)

        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        meta_oof_prob = cross_val_predict(
            LogisticRegression(C=self.meta_c, max_iter=1000, solver="lbfgs", random_state=self.random_state),
            X_meta,
            y_arr,
            cv=cv,
            method="predict_proba",
            n_jobs=1,
        )[:, 1]
        self.meta_oof_prob_ = meta_oof_prob
        self.optimal_threshold, self.threshold_sweep_ = find_optimal_threshold(y_arr, meta_oof_prob)
        self.oof_metrics_optimal_ = evaluate_predictions(y_arr, meta_oof_prob, threshold=self.optimal_threshold)

        self.meta_learner.fit(X_meta, y_arr)
        return self

    def predict_proba(
        self,
        test_prob_matrix: np.ndarray,
        X_test_features: np.ndarray | pd.DataFrame | None = None,
    ) -> np.ndarray:
        """Predict positive-class probabilities from base test probabilities."""
        X_meta = self._build_meta_matrix(test_prob_matrix, X_test_features, fit_scaler=False)
        return self.meta_learner.predict_proba(X_meta)[:, 1]

    def predict(
        self,
        test_prob_matrix: np.ndarray,
        X_test_features: np.ndarray | pd.DataFrame | None = None,
        threshold: float | None = None,
    ) -> np.ndarray:
        """Predict binary fraud labels using optimal_threshold unless overridden."""
        t = self.optimal_threshold if threshold is None else threshold
        return (self.predict_proba(test_prob_matrix, X_test_features) >= t).astype(int)


def evaluate_simple_ensembles(
    oof_probs: dict[str, np.ndarray],
    test_probs: dict[str, np.ndarray],
    base_thresholds: dict[str, float],
    y_train: np.ndarray | pd.Series,
    y_test: np.ndarray | pd.Series,
) -> dict[str, Any]:
    """Evaluate simple probability averaging and majority voting baselines."""
    oof_stack = np.column_stack(list(oof_probs.values()))
    test_stack = np.column_stack(list(test_probs.values()))

    # 1. Simple probability averaging + OOF threshold tuning
    avg_oof = oof_stack.mean(axis=1)
    avg_test = test_stack.mean(axis=1)
    avg_thresh, _ = find_optimal_threshold(y_train, avg_oof)
    avg_metrics = evaluate_predictions(y_test, avg_test, threshold=avg_thresh)

    # 2. Majority voting (at least 2 of 4 base models flag fraud at their OOF-optimal thresholds)
    votes_test = np.column_stack(
        [(test_probs[name] >= base_thresholds[name]).astype(int) for name in test_probs]
    )
    maj_pred = (votes_test.sum(axis=1) >= (len(test_probs) // 2 + 1)).astype(int)
    from sklearn.metrics import f1_score, precision_score, recall_score

    maj_metrics = {
        "precision": float(precision_score(y_test, maj_pred, zero_division=0)),
        "recall": float(recall_score(y_test, maj_pred, zero_division=0)),
        "f1": float(f1_score(y_test, maj_pred, zero_division=0)),
        "roc_auc": None,
        "pr_auc": None,
    }

    return {
        "Simple Average": {"threshold": avg_thresh, "y_prob": avg_test, "y_pred": (avg_test >= avg_thresh).astype(int), "metrics": avg_metrics},
        "Majority Voting": {"threshold": None, "y_prob": None, "y_pred": maj_pred, "metrics": maj_metrics},
    }
