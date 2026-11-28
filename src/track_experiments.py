"""MLflow experiment tracking pipeline for FraudShield (Phase 7B).

Logs:
- Experiment: `fraudshield-model-comparison`
- Phase 3 baseline runs (Logistic Regression, Random Forest, XGBoost)
- Phase 4 GridSearchCV parent run + nested child runs for each grid candidate
- Final tuned model artifact via `mlflow.sklearn.log_model()`
- SHAP summary, Confusion Matrix, and ROC Curve plot artifacts via `mlflow.log_artifact()`
- Custom operational metrics (`optimal_threshold`, `false_positive_count`, `false_positive_rate`)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from src.preprocess import DEFAULT_DATA_PATH, load_raw_data, remove_duplicates, split_train_test
from src.train import get_candidate_models

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
MODELS_DIR: Path = PROJECT_ROOT / "models"
EXPERIMENT_NAME: str = "fraudshield-model-comparison"


def _sanitize_param(val: Any) -> str | int | float | bool:
    if val is None or isinstance(val, (str, int, float, bool)):
        return "None" if val is None else val
    return str(val)


def _generate_evaluation_plots(
    best_pipeline: Any,
    X_test_raw: pd.DataFrame,
    y_test: pd.Series,
    optimal_threshold: float,
    output_dir: Path,
) -> dict[str, Path]:
    """Generate SHAP summary, confusion matrix, and ROC curve PNGs from the tuned pipeline."""
    output_dir.mkdir(parents=True, exist_ok=True)
    test_proba = best_pipeline.predict_proba(X_test_raw)[:, 1]
    y_pred_opt = (test_proba >= optimal_threshold).astype(int)

    # 1. Confusion Matrix heatmap at optimized threshold
    cm = confusion_matrix(y_test, y_pred_opt)
    cm_path = output_dir / "confusion_matrix.png"
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Greens",
        cbar=False,
        xticklabels=["Pred Legit (0)", "Pred Fraud (1)"],
        yticklabels=["True Legit (0)", "True Fraud (1)"],
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix (Tuned Random Forest @ t={optimal_threshold:.2f})")
    plt.tight_layout()
    fig.savefig(cm_path, dpi=140)
    plt.close(fig)

    # 2. ROC Curve
    fpr, tpr, _ = roc_curve(y_test, test_proba)
    roc_auc = roc_auc_score(y_test, test_proba)
    roc_path = output_dir / "roc_curve.png"
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.plot(fpr, tpr, color="#2b6cb0", linewidth=2.2, label=f"Tuned Random Forest (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1)
    ax.set_title("ROC Curve — Held-Out Test Set")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(roc_path, dpi=140)
    plt.close(fig)

    # 3. SHAP Summary Plot (95 fraud rows + 205 sampled legitimate rows)
    feature_engineer = best_pipeline.named_steps["feature_engineer"]
    scaler = best_pipeline.named_steps["scaler"]
    rf_model = best_pipeline.named_steps["model"]

    fraud_idx = y_test[y_test == 1].index
    legit_idx = y_test[y_test == 0].sample(n=205, random_state=42).index
    sample_idx = fraud_idx.append(legit_idx)

    X_sample_fe = feature_engineer.transform(X_test_raw.loc[sample_idx])
    X_sample_scaled = pd.DataFrame(
        scaler.transform(X_sample_fe),
        columns=feature_engineer.feature_names_out_,
        index=X_sample_fe.index,
    )

    explainer = shap.TreeExplainer(rf_model)
    shap_exp = explainer(X_sample_scaled)
    shap_fraud = shap.Explanation(
        values=shap_exp.values[:, :, 1],
        base_values=shap_exp.base_values[:, 1],
        data=X_sample_fe.values,
        feature_names=list(feature_engineer.feature_names_out_),
    )

    shap_path = output_dir / "shap_summary.png"
    plt.figure(figsize=(9.5, 6))
    shap.plots.beeswarm(shap_fraud, max_display=15, show=False)
    plt.title("SHAP Summary Plot — Top 15 Fraud Drivers")
    plt.tight_layout()
    plt.savefig(shap_path, dpi=140, bbox_inches="tight")
    plt.close()

    return {
        "confusion_matrix": cm_path,
        "roc_curve": roc_path,
        "shap_summary": shap_path,
    }


def log_all_experiments(
    data_path: str | Path = DEFAULT_DATA_PATH,
    models_dir: str | Path = MODELS_DIR,
    experiment_name: str = EXPERIMENT_NAME,
    tracking_uri: str | None = None,
) -> dict[str, Any]:
    """Log Phase 3 comparison runs, Phase 4 nested GridSearchCV runs, model, and plots to MLflow."""
    m_dir = Path(models_dir)
    comparison_df = pd.read_csv(m_dir / "model_comparison.csv")
    tuning_results_df = pd.read_csv(m_dir / "phase4_tuning_results.csv")
    tuning_summary = json.loads((m_dir / "phase4_tuning_summary.json").read_text(encoding="utf-8"))
    metadata = json.loads((m_dir / "metadata.json").read_text(encoding="utf-8"))
    best_pipeline = joblib.load(m_dir / "best_model.joblib")

    raw_df = load_raw_data(data_path)
    clean_df, _ = remove_duplicates(raw_df)
    _, X_test_raw, _, y_test = split_train_test(clean_df, test_size=0.2, random_state=42)

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    candidates = get_candidate_models(random_state=42)
    baseline_run_ids: dict[str, str] = {}

    # 1. Log the 3 Phase 3 candidate model runs
    for _, row in comparison_df.iterrows():
        model_name = str(row["Model"])
        estimator = candidates[model_name]
        run_name = f"{model_name.replace(' ', '_')}_Baseline"

        with mlflow.start_run(run_name=run_name) as run:
            params = {f"model__{k}": _sanitize_param(v) for k, v in estimator.get_params().items()}
            params.update(
                {
                    "model_name": model_name,
                    "phase": "phase3_comparison",
                    "cv_folds": 5,
                    "smote_random_state": 42,
                    "cap_amount_quantile": 0.999,
                    "classification_threshold": 0.50,
                }
            )
            mlflow.log_params(params)

            mlflow.log_metrics(
                {
                    "cv_f1_mean": float(row["CV F1 (Mean)"]),
                    "cv_f1_std": float(row["CV F1 (Std)"]),
                    "cv_roc_auc": float(row["CV ROC-AUC (Mean)"]),
                    "cv_precision_mean": float(row["CV Precision (Mean)"]),
                    "cv_recall_mean": float(row["CV Recall (Mean)"]),
                    "cv_pr_auc_mean": float(row["CV PR-AUC (Mean)"]),
                    "test_precision": float(row["Test Precision"]),
                    "test_recall": float(row["Test Recall"]),
                    "test_f1": float(row["Test F1"]),
                    "test_roc_auc": float(row["Test ROC-AUC"]),
                    "test_pr_auc": float(row["Test PR-AUC"]),
                    "training_time_sec": float(row["Fit+CV Time (s)"]),
                }
            )
            mlflow.set_tag("stage", "baseline_comparison")
            baseline_run_ids[model_name] = run.info.run_id

    # 2. Log Phase 4 GridSearchCV parent run + nested child runs for every grid candidate
    optimal_threshold = float(metadata["optimal_threshold"])
    cm_opt = metadata["confusion_matrix_optimal"]
    fp_count = int(cm_opt["fp"])
    tn_count = int(cm_opt["tn"])
    fp_rate = float(fp_count / (fp_count + tn_count))
    opt_metrics = metadata["test_metrics_optimal_threshold"]

    with tempfile.TemporaryDirectory() as tmp_dir:
        plot_paths = _generate_evaluation_plots(
            best_pipeline=best_pipeline,
            X_test_raw=X_test_raw,
            y_test=y_test,
            optimal_threshold=optimal_threshold,
            output_dir=Path(tmp_dir),
        )

        with mlflow.start_run(run_name="Random_Forest_GridSearchCV_Tuned") as parent_run:
            best_rf_params = best_pipeline.named_steps["model"].get_params()
            parent_params = {f"model__{k}": _sanitize_param(v) for k, v in best_rf_params.items()}
            parent_params.update(
                {
                    "model_name": str(tuning_summary["model_name"]),
                    "phase": "phase4_tuning_and_phase5_6_eval",
                    "search_method": str(tuning_summary["search_method"]),
                    "cv_folds": int(tuning_summary["cv_folds"]),
                    "scoring": str(tuning_summary["scoring"]),
                    "n_candidates": int(tuning_summary["n_candidates"]),
                    "smote_random_state": 42,
                    "cap_amount_quantile": 0.999,
                }
            )
            mlflow.log_params(parent_params)

            mlflow.log_metrics(
                {
                    "cv_f1_mean": float(tuning_summary["tuned_cv_f1"]),
                    "cv_f1_delta": float(tuning_summary["cv_f1_delta"]),
                    "baseline_cv_f1": float(tuning_summary["baseline_cv_f1"]),
                    "test_precision": float(opt_metrics["precision"]),
                    "test_recall": float(opt_metrics["recall"]),
                    "test_f1": float(opt_metrics["f1"]),
                    "test_roc_auc": float(opt_metrics["roc_auc"]),
                    "test_pr_auc": float(opt_metrics["pr_auc"]),
                    "test_f1_at_0_50": float(tuning_summary["tuned_test_metrics"]["f1"]),
                    "training_time_sec": float(tuning_summary["tuning_time_sec"]),
                    "optimal_threshold": optimal_threshold,
                    "false_positive_count": float(fp_count),
                    "false_positive_rate": fp_rate,
                }
            )
            mlflow.set_tag("stage", "tuned_final_model")

            # Log final tuned pipeline artifact
            mlflow.sklearn.log_model(
                sk_model=best_pipeline,
                name="best_model",
                input_example=X_test_raw.iloc[:3].astype("float64"),
                skops_trusted_types=[
                    "imblearn.over_sampling._smote.base.SMOTE",
                    "imblearn.pipeline.Pipeline",
                    "sklearn.tree._tree.Tree",
                    "src.preprocess.FraudFeatureEngineer",
                ],
            )

            # Log SHAP summary, confusion matrix, and ROC curve images
            mlflow.log_artifact(str(plot_paths["shap_summary"]), artifact_path="plots")
            mlflow.log_artifact(str(plot_paths["confusion_matrix"]), artifact_path="plots")
            mlflow.log_artifact(str(plot_paths["roc_curve"]), artifact_path="plots")

            # Nested child runs for all GridSearchCV candidates
            child_run_ids: list[str] = []
            for _, cand in tuning_results_df.iterrows():
                rank = int(cand["rank_test_score"])
                raw_depth = cand["param_model__max_depth"]
                max_depth_val = "None" if pd.isna(raw_depth) else int(raw_depth)
                child_name = (
                    f"rf_grid_rank_{rank:02d}_"
                    f"est{int(cand['param_model__n_estimators'])}_"
                    f"d{max_depth_val}"
                )
                with mlflow.start_run(run_name=child_name, nested=True) as child_run:
                    mlflow.log_params(
                        {
                            "n_estimators": int(cand["param_model__n_estimators"]),
                            "max_depth": max_depth_val,
                            "min_samples_split": int(cand["param_model__min_samples_split"]),
                            "min_samples_leaf": int(cand["param_model__min_samples_leaf"]),
                            "rank_test_score": rank,
                        }
                    )
                    mlflow.log_metrics(
                        {
                            "cv_f1_mean": float(cand["mean_test_score"]),
                            "cv_f1_std": float(cand["std_test_score"]),
                            "mean_fit_time_sec": float(cand["mean_fit_time"]),
                            "mean_score_time_sec": float(cand["mean_score_time"]),
                        }
                    )
                    mlflow.set_tag("stage", "gridsearch_candidate")
                    child_run_ids.append(child_run.info.run_id)

    return {
        "experiment_name": experiment_name,
        "tracking_uri": mlflow.get_tracking_uri(),
        "baseline_run_ids": baseline_run_ids,
        "tuning_parent_run_id": parent_run.info.run_id,
        "nested_child_run_ids": child_run_ids,
        "custom_metrics": {
            "optimal_threshold": optimal_threshold,
            "false_positive_count": fp_count,
            "false_positive_rate": fp_rate,
        },
    }


if __name__ == "__main__":
    summary = log_all_experiments()
    print(json.dumps(summary, indent=2))
