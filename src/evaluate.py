"""Comprehensive model evaluation suite (`ModelEvaluator`) for Phase 10."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


class ModelEvaluator:
    """Uniform evaluation, plotting, and diagnostic metric computation for binary classifiers."""

    def __init__(
        self,
        y_true: np.ndarray | pd.Series,
        y_pred: np.ndarray | pd.Series,
        y_prob: np.ndarray | pd.Series | None = None,
        model_name: str = "Model",
    ) -> None:
        self.y_true = np.asarray(y_true, dtype=int)
        self.y_pred = np.asarray(y_pred, dtype=int)
        self.y_prob = None if y_prob is None else np.asarray(y_prob, dtype=np.float64)
        self.model_name = model_name

    def compute_all_metrics(self) -> dict[str, float | int | None]:
        """Compute full suite of imbalance, rate, calibration, and confusion-matrix metrics."""
        cm = confusion_matrix(self.y_true, self.y_pred, labels=[0, 1])
        tn, fp, fn, tp = [int(v) for v in cm.ravel()]

        tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        tnr = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
        ppv = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        npv = float(tn / (tn + fn)) if (tn + fn) > 0 else 0.0

        roc_auc: float | None = None
        pr_auc: float | None = None
        mae: float | None = None
        if self.y_prob is not None:
            roc_auc = float(roc_auc_score(self.y_true, self.y_prob))
            pr_auc = float(average_precision_score(self.y_true, self.y_prob))
            mae = float(mean_absolute_error(self.y_true, self.y_prob))

        return {
            "precision": float(precision_score(self.y_true, self.y_pred, zero_division=0)),
            "recall": float(recall_score(self.y_true, self.y_pred, zero_division=0)),
            "f1": float(f1_score(self.y_true, self.y_pred, zero_division=0)),
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "mae": mae,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "tpr": tpr,
            "tnr": tnr,
            "fpr": fpr,
            "fnr": fnr,
            "ppv": ppv,
            "npv": npv,
            "false_positive_count": fp,
            "false_positive_rate": fpr,
        }

    def generate_classification_report(self) -> dict[str, Any]:
        """Return sklearn classification_report as a structured dictionary."""
        return classification_report(
            self.y_true,
            self.y_pred,
            target_names=["Legitimate (0)", "Fraud (1)"],
            output_dict=True,
            zero_division=0,
        )

    def plot_confusion_matrix(self, save_path: str | Path | None = None, title_suffix: str = "") -> plt.Figure:
        """Plot count-based and row-normalized confusion matrices side by side."""
        cm = confusion_matrix(self.y_true, self.y_pred, labels=[0, 1])
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm.astype(float), np.where(row_sums == 0, 1, row_sums))

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
        labels = ["Legit (0)", "Fraud (1)"]

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=labels,
            yticklabels=labels,
            ax=axes[0],
        )
        axes[0].set_title(f"{self.model_name} — Counts{title_suffix}")
        axes[0].set_xlabel("Predicted")
        axes[0].set_ylabel("Actual")

        sns.heatmap(
            cm_norm * 100.0,
            annot=True,
            fmt=".2f",
            cmap="Greens",
            cbar=False,
            xticklabels=labels,
            yticklabels=labels,
            ax=axes[1],
        )
        axes[1].set_title(f"{self.model_name} — Normalized (%){title_suffix}")
        axes[1].set_xlabel("Predicted")
        axes[1].set_ylabel("Actual")

        plt.tight_layout()
        if save_path is not None:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=140, bbox_inches="tight")
        return fig

    def plot_roc_curve(self, save_path: str | Path | None = None) -> plt.Figure:
        """Plot ROC curve with AUC score and diagonal random baseline."""
        if self.y_prob is None:
            raise ValueError(f"{self.model_name}: y_prob is required for ROC curve.")
        fpr, tpr, _ = roc_curve(self.y_true, self.y_prob)
        auc = roc_auc_score(self.y_true, self.y_prob)

        fig, ax = plt.subplots(figsize=(6.2, 4.8))
        ax.plot(fpr, tpr, linewidth=2.2, color="#2b6cb0", label=f"{self.model_name} (AUC = {auc:.4f})")
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1, label="Random Baseline")
        ax.set_title(f"ROC Curve — {self.model_name}")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate (Recall)")
        ax.legend(loc="lower right")
        plt.tight_layout()
        if save_path is not None:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=140, bbox_inches="tight")
        return fig

    def plot_precision_recall_curve(self, save_path: str | Path | None = None) -> plt.Figure:
        """Plot Precision-Recall curve with Average Precision and dataset prevalence baseline."""
        if self.y_prob is None:
            raise ValueError(f"{self.model_name}: y_prob is required for Precision-Recall curve.")
        prec, rec, _ = precision_recall_curve(self.y_true, self.y_prob)
        ap = average_precision_score(self.y_true, self.y_prob)
        prevalence = float(self.y_true.mean())

        fig, ax = plt.subplots(figsize=(6.2, 4.8))
        ax.plot(rec, prec, linewidth=2.2, color="#e53e3e", label=f"{self.model_name} (AP = {ap:.4f})")
        ax.axhline(prevalence, linestyle="--", color="gray", linewidth=1, label=f"No-Skill ({prevalence:.5f})")
        ax.set_title(f"Precision-Recall Curve — {self.model_name}")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.05)
        ax.legend(loc="lower left")
        plt.tight_layout()
        if save_path is not None:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=140, bbox_inches="tight")
        return fig

    def plot_threshold_analysis(
        self,
        optimal_threshold: float | None = None,
        save_path: str | Path | None = None,
    ) -> plt.Figure:
        """Plot Precision, Recall, and F1 across thresholds (0.01 to 0.99)."""
        if self.y_prob is None:
            raise ValueError(f"{self.model_name}: y_prob is required for threshold analysis.")
        thresholds = np.round(np.arange(0.01, 1.00, 0.01), 2)
        precs, recs, f1s = [], [], []
        for t in thresholds:
            yp = (self.y_prob >= t).astype(int)
            precs.append(precision_score(self.y_true, yp, zero_division=0))
            recs.append(recall_score(self.y_true, yp, zero_division=0))
            f1s.append(f1_score(self.y_true, yp, zero_division=0))

        opt_t = optimal_threshold if optimal_threshold is not None else float(thresholds[int(np.argmax(f1s))])

        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        ax.plot(thresholds, precs, label="Precision", linewidth=1.8, color="#2b6cb0")
        ax.plot(thresholds, recs, label="Recall", linewidth=1.8, color="#2f855a")
        ax.plot(thresholds, f1s, label="F1 Score", linewidth=2.2, color="#e53e3e")
        ax.axvline(opt_t, color="black", linestyle="--", linewidth=1.3, label=f"Optimal t* = {opt_t:.2f}")
        ax.set_title(f"Threshold Sensitivity Analysis — {self.model_name}")
        ax.set_xlabel("Threshold")
        ax.set_ylabel("Score")
        ax.set_xlim(0, 1.0)
        ax.set_ylim(0, 1.05)
        ax.legend(loc="lower left")
        plt.tight_layout()
        if save_path is not None:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=140, bbox_inches="tight")
        return fig

    @staticmethod
    def compare_models(
        models_data: list[tuple[str, np.ndarray, np.ndarray, np.ndarray | None]],
        save_roc_path: str | Path | None = None,
        save_pr_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Generate overlay ROC & PR curves and side-by-side comparison DataFrame across models."""
        rows: list[dict[str, Any]] = []
        fig_roc, ax_roc = plt.subplots(figsize=(8, 6))
        fig_pr, ax_pr = plt.subplots(figsize=(8, 6))

        prevalence = float(np.asarray(models_data[0][1]).mean()) if models_data else 0.00172

        for name, y_true, y_pred, y_prob in models_data:
            ev = ModelEvaluator(y_true, y_pred, y_prob, model_name=name)
            m = ev.compute_all_metrics()
            rows.append({"Model": name, **m})

            if y_prob is not None:
                fpr, tpr, _ = roc_curve(ev.y_true, ev.y_prob)
                ax_roc.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {m['roc_auc']:.4f})")

                prec, rec, _ = precision_recall_curve(ev.y_true, ev.y_prob)
                ax_pr.plot(rec, prec, linewidth=2, label=f"{name} (AP = {m['pr_auc']:.4f})")

        ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.2, label="Random Baseline (AUC = 0.5000)")
        ax_roc.set_title("ROC Curves Comparison — FraudShield Models")
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate (Recall)")
        ax_roc.legend(loc="lower right", fontsize=9)
        fig_roc.tight_layout()
        if save_roc_path is not None:
            Path(save_roc_path).parent.mkdir(parents=True, exist_ok=True)
            fig_roc.savefig(save_roc_path, dpi=140, bbox_inches="tight")

        ax_pr.axhline(prevalence, linestyle="--", color="gray", linewidth=1.2, label=f"No-Skill Prevalence ({prevalence:.5f})")
        ax_pr.set_title("Precision-Recall Curves Comparison — FraudShield Models")
        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_pr.set_xlim(0, 1.02)
        ax_pr.set_ylim(0, 1.05)
        ax_pr.legend(loc="lower left", fontsize=9)
        fig_pr.tight_layout()
        if save_pr_path is not None:
            Path(save_pr_path).parent.mkdir(parents=True, exist_ok=True)
            fig_pr.savefig(save_pr_path, dpi=140, bbox_inches="tight")

        return {
            "metrics_df": pd.DataFrame(rows).sort_values("f1", ascending=False).reset_index(drop=True),
            "roc_fig": fig_roc,
            "pr_fig": fig_pr,
        }
