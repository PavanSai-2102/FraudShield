"""Weights & Biases (`WandBTracker`) integration for Phase 12."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import wandb

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
MODELS_DIR: Path = PROJECT_ROOT / "models"
ASSETS_DIR: Path = PROJECT_ROOT / "assets"
DATA_PATH: Path = PROJECT_ROOT / "data" / "creditcard.csv"


def has_wandb_auth() -> bool:
    """Return True if W&B API credentials are available via env var or ~/.netrc."""
    if os.environ.get("WANDB_API_KEY"):
        return True
    netrc = Path.home() / ".netrc"
    if netrc.exists() and "api.wandb.ai" in netrc.read_text(encoding="utf-8", errors="ignore"):
        return True
    return False


def compute_file_sha256(file_path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a dataset or artifact file for lineage tracking."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


class WandBTracker:
    """Reusable Weights & Biases tracker for FraudShield experiments, tables, plots, and artifacts."""

    def __init__(
        self,
        project: str = "fraudshield-model-comparison",
        mode: str | None = None,
    ) -> None:
        self.project = project
        self.mode = mode or ("online" if has_wandb_auth() else "offline")
        self.run: wandb.sdk.wandb_run.Run | None = None

    def init_run(
        self,
        model_name: str,
        config: dict[str, Any] | None = None,
        group: str | None = None,
        tags: list[str] | None = None,
    ) -> wandb.sdk.wandb_run.Run:
        """Initialize a W&B run with hyperparameters as config."""
        self.run = wandb.init(
            project=self.project,
            name=model_name,
            config=config or {},
            group=group,
            tags=tags,
            mode=self.mode,
            dir=str(PROJECT_ROOT),
            reinit=True,
        )
        return self.run

    def log_metrics(self, metrics_dict: dict[str, float | int], step: int | None = None) -> None:
        """Log scalar metrics, optionally tied to an epoch step."""
        if self.run is None:
            raise RuntimeError("Call init_run() before log_metrics().")
        if step is not None:
            self.run.log(metrics_dict, step=step)
        else:
            self.run.log(metrics_dict)

    def log_plots(self, plot_paths: dict[str, str | Path]) -> None:
        """Upload evaluation and explainability plot images as W&B media."""
        if self.run is None:
            raise RuntimeError("Call init_run() before log_plots().")
        media = {name: wandb.Image(str(path)) for name, path in plot_paths.items() if Path(path).exists()}
        if media:
            self.run.log(media)

    def log_table(self, dataframe: pd.DataFrame, name: str) -> None:
        """Log a pandas DataFrame as an interactive W&B Table."""
        if self.run is None:
            raise RuntimeError("Call init_run() before log_table().")
        table = wandb.Table(dataframe=dataframe)
        self.run.log({name: table})

    def finish(self) -> None:
        """Finalize the active W&B run."""
        if self.run is not None:
            self.run.finish()
            self.run = None


def log_all_models(
    models_dir: str | Path = MODELS_DIR,
    assets_dir: str | Path = ASSETS_DIR,
    data_path: str | Path = DATA_PATH,
    mode: str | None = None,
) -> dict[str, Any]:
    """Log Phase 4 GridSearchCV sweeps, Phase 8 PyTorch curves, master comparison table, and model artifacts."""
    m_dir = Path(models_dir)
    a_dir = Path(assets_dir)
    tracker = WandBTracker(project="fraudshield-model-comparison", mode=mode)

    # 1. Log GridSearchCV candidates in sweep group
    tuning_df = pd.read_csv(m_dir / "phase4_tuning_results.csv")
    sweep_run_ids: list[str] = []
    for _, cand in tuning_df.iterrows():
        rank = int(cand["rank_test_score"])
        raw_depth = cand["param_model__max_depth"]
        max_depth = "None" if pd.isna(raw_depth) else int(raw_depth)
        cfg = {
            "n_estimators": int(cand["param_model__n_estimators"]),
            "max_depth": max_depth,
            "min_samples_split": int(cand["param_model__min_samples_split"]),
            "min_samples_leaf": int(cand["param_model__min_samples_leaf"]),
            "rank": rank,
        }
        r = tracker.init_run(f"rf_grid_rank_{rank:02d}", config=cfg, group="gridsearch-rf-sweep", tags=["gridsearch"])
        tracker.log_metrics(
            {
                "cv_f1_mean": float(cand["mean_test_score"]),
                "cv_f1_std": float(cand["std_test_score"]),
                "mean_fit_time_sec": float(cand["mean_fit_time"]),
            }
        )
        sweep_run_ids.append(r.id)
        tracker.finish()

    # 2. Log PyTorch per-epoch training curves
    pt_summary = json.loads((m_dir / "phase8_pytorch_summary.json").read_text(encoding="utf-8"))
    pt_hist = pd.read_csv(m_dir / "pytorch_training_history.csv")
    r_pt = tracker.init_run(
        "PyTorch_FraudNet_Curves",
        config={
            "architecture": pt_summary["architecture"],
            "learning_rate": pt_summary["learning_rate"],
            "batch_size": pt_summary["batch_size"],
            "pos_weight": round(pt_summary["pos_weight"], 2),
            "optimizer": pt_summary["optimizer"],
        },
        tags=["deep_learning", "pytorch"],
    )
    for _, row in pt_hist.iterrows():
        ep = int(row["epoch"])
        tracker.log_metrics(
            {
                "train_loss": float(row["train_loss"]),
                "val_loss": float(row["val_loss"]),
                "val_f1": float(row["val_f1"]),
                "val_precision": float(row["val_precision"]),
                "val_recall": float(row["val_recall"]),
                "lr": float(row["lr"]),
                "epoch": ep,
            },
            step=ep,
        )
    r_pt.summary["early_stop_epoch"] = pt_summary["early_stop_epoch"]
    r_pt.summary["test_f1_optimal"] = pt_summary["test_metrics_optimal"]["f1"]
    tracker.finish()

    # 3. Master comparison dashboard run + wandb.Table + plots + artifact versioning
    master_df = pd.read_csv(m_dir / "model_comparison_master.csv")
    all_eval_df = pd.read_csv(m_dir / "phase10_all_metrics.csv")
    base_comp_df = pd.read_csv(m_dir / "model_comparison_4models.csv")

    time_map = {str(r["Model"]): float(r["Fit+CV Time (s)"]) for _, r in base_comp_df.iterrows()}
    unsup_sum = json.loads((m_dir / "phase9_unsupervised_summary.json").read_text(encoding="utf-8"))
    ens_sum = json.loads((m_dir / "phase11_ensemble_summary.json").read_text(encoding="utf-8"))
    for u_name in ["Isolation Forest", "LOF", "DBSCAN"]:
        time_map[u_name] = float(unsup_sum[u_name]["training_time_sec"])

    fp_map: dict[str, int] = {}
    pr_auc_map: dict[str, float] = {}
    for _, r in all_eval_df.iterrows():
        if "default" not in str(r["Threshold"]):
            fp_map[str(r["Model"])] = int(r["fp"])
            if pd.notna(r["pr_auc"]):
                pr_auc_map[str(r["Model"])] = float(r["pr_auc"])
    fp_map["Stacked Ensemble (LR Meta)"] = int(ens_sum["pure_stacking"]["test_metrics"]["false_positive_count"])
    pr_auc_map["Stacked Ensemble (LR Meta)"] = float(ens_sum["pure_stacking"]["test_metrics"]["pr_auc"])

    columns = [
        "Model",
        "Type",
        "Test_F1",
        "Test_Precision",
        "Test_Recall",
        "Test_ROC_AUC",
        "Test_PR_AUC",
        "False_Positives",
        "Training_Time_sec",
    ]
    comp_table = wandb.Table(columns=columns)
    for _, r in master_df.iterrows():
        m_name = str(r["Model"])
        roc_val = None if str(r["Test ROC-AUC"]) == "N/A" else float(r["Test ROC-AUC"])
        comp_table.add_data(
            m_name,
            str(r["Type"]),
            float(r["Test F1"]),
            float(r["Test Precision"]),
            float(r["Test Recall"]),
            roc_val,
            pr_auc_map.get(m_name, None),
            fp_map.get(m_name, None),
            time_map.get(m_name, None),
        )

    dataset_sha256 = compute_file_sha256(data_path) if Path(data_path).exists() else "unavailable"
    r_dash = tracker.init_run(
        "FraudShield_Master_Dashboard",
        config={"dataset_sha256": dataset_sha256, "n_models": len(master_df)},
        tags=["summary", "dashboard"],
    )
    r_dash.log({"model_comparison": comp_table})
    r_dash.log(
        {
            "f1_comparison_bar": wandb.plot.bar(comp_table, "Model", "Test_F1", title="Test F1 Across All Models"),
            "precision_recall_scatter": wandb.plot.scatter(
                comp_table, "Test_Recall", "Test_Precision", title="Precision vs Recall Trade-off"
            ),
        }
    )

    plot_dict = {
        "roc_curves_comparison": a_dir / "roc_curves_comparison.png",
        "pr_curves_comparison": a_dir / "pr_curves_comparison.png",
        "error_analysis_fp": a_dir / "error_analysis_fp.png",
        "error_analysis_fn": a_dir / "error_analysis_fn.png",
        "confusion_matrix_random_forest": a_dir / "confusion_matrix_random_forest.png",
        "confusion_matrix_stacked_ensemble": a_dir / "confusion_matrix_stacked_ensemble.png",
    }
    tracker.log_plots(plot_dict)

    # Version best model + dataset fingerprint artifact
    model_artifact = wandb.Artifact("best-fraud-model", type="model", metadata={"dataset_sha256": dataset_sha256})
    model_artifact.add_file(str(m_dir / "best_model.joblib"))
    model_artifact.add_file(str(m_dir / "metadata.json"))
    r_dash.log_artifact(model_artifact)

    tracker.finish()

    summary = {
        "project": "fraudshield-model-comparison",
        "mode": tracker.mode,
        "sweep_runs_logged": len(sweep_run_ids),
        "pytorch_curve_run_id": r_pt.id,
        "dashboard_run_id": r_dash.id,
        "dataset_sha256": dataset_sha256,
    }
    with open(m_dir / "phase12_wandb_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    print(json.dumps(log_all_models(), indent=2))
