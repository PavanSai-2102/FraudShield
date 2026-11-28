"""PyTorch FraudNet architecture, Dataset wrapper, training loop, and 5-fold CV for Phase 8."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.preprocess import DEFAULT_DATA_PATH, FraudFeatureEngineer, load_raw_data, remove_duplicates, split_train_test
from src.train import evaluate_predictions, find_optimal_threshold

MODELS_DIR: Path = Path(__file__).resolve().parents[1] / "models"


class FraudDataset(Dataset):
    """PyTorch Dataset wrapping NumPy feature and optional target arrays."""

    def __init__(self, X: np.ndarray | pd.DataFrame, y: np.ndarray | pd.Series | None = None) -> None:
        X_arr = X.to_numpy(dtype=np.float32) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=np.float32)
        self.X = torch.from_numpy(X_arr)
        if y is not None:
            y_arr = y.to_numpy(dtype=np.float32) if isinstance(y, pd.Series) else np.asarray(y, dtype=np.float32)
            self.y: torch.Tensor | None = torch.from_numpy(y_arr).unsqueeze(1)
        else:
            self.y = None

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        if self.y is not None:
            return self.X[idx], self.y[idx]
        return self.X[idx]


class FraudNet(nn.Module):
    """Feedforward MLP for tabular credit card fraud detection.

    Returns raw logits from `forward()` for numerical stability with `BCEWithLogitsLoss`,
    and applies Sigmoid in `predict_proba()`.
    """

    def __init__(
        self,
        n_features: int = 39,
        dropout_rates: tuple[float, float, float] = (0.3, 0.3, 0.2),
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.dropout_rates = dropout_rates
        self.net = nn.Sequential(
            nn.Linear(n_features, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout_rates[0]),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout_rates[1]),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout_rates[2]),
            nn.Linear(32, 1),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    @torch.no_grad()
    def predict_proba_tensor(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        return self.sigmoid(self.forward(x))


def compute_pos_weight(y_train: np.ndarray | pd.Series) -> float:
    """Compute positive class weight (n_legitimate / n_fraud) from training labels."""
    y_arr = np.asarray(y_train)
    n_pos = int((y_arr == 1).sum())
    n_neg = int((y_arr == 0).sum())
    if n_pos == 0:
        raise ValueError("Cannot compute pos_weight with zero positive samples.")
    return float(n_neg / n_pos)


def _predict_numpy(model: FraudNet, X: np.ndarray | pd.DataFrame, batch_size: int = 2048, device: str = "cpu") -> np.ndarray:
    """Run batched inference and return 1D fraud probabilities."""
    dataset = FraudDataset(X)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model.eval()
    probs: list[np.ndarray] = []
    with torch.no_grad():
        for X_batch in loader:
            X_batch = X_batch.to(device)
            p = model.predict_proba_tensor(X_batch).squeeze(1).cpu().numpy()
            probs.append(p)
    return np.concatenate(probs, axis=0)


def train_model(
    X_train: np.ndarray | pd.DataFrame,
    y_train: np.ndarray | pd.Series,
    X_val: np.ndarray | pd.DataFrame,
    y_val: np.ndarray | pd.Series,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    epochs: int = 100,
    batch_size: int = 512,
    pos_weight: float | None = None,
    patience: int = 10,
    lr_patience: int = 5,
    lr_factor: float = 0.5,
    random_state: int = 42,
    device: str = "cpu",
) -> tuple[FraudNet, list[dict[str, float]], int]:
    """Train FraudNet with class-weighted BCEWithLogitsLoss, ReduceLROnPlateau, and val-F1 early stopping."""
    torch.manual_seed(random_state)
    np.random.seed(random_state)

    X_tr_arr = X_train.to_numpy(dtype=np.float32) if isinstance(X_train, pd.DataFrame) else np.asarray(X_train, dtype=np.float32)
    y_tr_arr = y_train.to_numpy(dtype=np.float32) if isinstance(y_train, pd.Series) else np.asarray(y_train, dtype=np.float32)
    X_va_arr = X_val.to_numpy(dtype=np.float32) if isinstance(X_val, pd.DataFrame) else np.asarray(X_val, dtype=np.float32)
    y_va_arr = y_val.to_numpy(dtype=np.float32) if isinstance(y_val, pd.Series) else np.asarray(y_val, dtype=np.float32)

    if pos_weight is None:
        pos_weight = compute_pos_weight(y_tr_arr)

    model = FraudNet(n_features=X_tr_arr.shape[1]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        patience=lr_patience,
        factor=lr_factor,
    )

    drop_last = (len(X_tr_arr) % batch_size) == 1
    train_loader = DataLoader(FraudDataset(X_tr_arr, y_tr_arr), batch_size=batch_size, shuffle=True, drop_last=drop_last)
    val_loader = DataLoader(FraudDataset(X_va_arr, y_va_arr), batch_size=2048, shuffle=False)

    history: list[dict[str, float]] = []
    best_val_f1 = -1.0
    best_epoch = 1
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        n_train_seen = 0
        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            logits = model(X_b)
            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.item()) * len(X_b)
            n_train_seen += len(X_b)

        train_loss = train_loss_sum / max(n_train_seen, 1)

        # Validation step
        model.eval()
        val_loss_sum = 0.0
        n_val_seen = 0
        val_probs_list: list[np.ndarray] = []
        with torch.no_grad():
            for X_b, y_b in val_loader:
                X_b, y_b = X_b.to(device), y_b.to(device)
                logits = model(X_b)
                loss = criterion(logits, y_b)
                val_loss_sum += float(loss.item()) * len(X_b)
                n_val_seen += len(X_b)
                val_probs_list.append(torch.sigmoid(logits).squeeze(1).cpu().numpy())

        val_loss = val_loss_sum / max(n_val_seen, 1)
        val_probs = np.concatenate(val_probs_list, axis=0)
        val_preds = (val_probs >= 0.5).astype(int)

        val_f1 = float(f1_score(y_va_arr, val_preds, zero_division=0))
        val_prec = float(precision_score(y_va_arr, val_preds, zero_division=0))
        val_rec = float(recall_score(y_va_arr, val_preds, zero_division=0))
        current_lr = float(optimizer.param_groups[0]["lr"])

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_f1": val_f1,
                "val_precision": val_prec,
                "val_recall": val_rec,
                "lr": current_lr,
            }
        )

        scheduler.step(val_loss)

        if val_f1 > best_val_f1 + 1e-6:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    return model, history, best_epoch


def cross_validate_pytorch(
    X_train_raw: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
    epochs: int = 100,
    batch_size: int = 512,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    patience: int = 10,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run 5-fold Stratified CV with leak-free scaling inside each fold and collect OOF probabilities."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_proba = np.zeros(len(X_train_raw), dtype=np.float64)
    fold_metrics: list[dict[str, float]] = []

    for fold_idx, (tr_pos, va_pos) in enumerate(skf.split(X_train_raw, y_train), start=1):
        X_fold_tr_raw = X_train_raw.iloc[tr_pos]
        y_fold_tr = y_train.iloc[tr_pos]
        X_fold_va_raw = X_train_raw.iloc[va_pos]
        y_fold_va = y_train.iloc[va_pos]

        # Carve internal 80/20 early-stopping split from the fold's training data
        X_sub_tr_raw, X_sub_es_raw, y_sub_tr, y_sub_es = train_test_split(
            X_fold_tr_raw,
            y_fold_tr,
            test_size=0.2,
            stratify=y_fold_tr,
            random_state=random_state + fold_idx,
        )

        fe = FraudFeatureEngineer(cap_amount_quantile=0.999)
        X_sub_tr_fe = fe.fit_transform(X_sub_tr_raw)
        X_sub_es_fe = fe.transform(X_sub_es_raw)
        X_fold_va_fe = fe.transform(X_fold_va_raw)

        scaler = StandardScaler()
        X_sub_tr_sc = scaler.fit_transform(X_sub_tr_fe)
        X_sub_es_sc = scaler.transform(X_sub_es_fe)
        X_fold_va_sc = scaler.transform(X_fold_va_fe)

        pos_w = compute_pos_weight(y_sub_tr)
        fold_model, _, best_ep = train_model(
            X_sub_tr_sc,
            y_sub_tr,
            X_sub_es_sc,
            y_sub_es,
            lr=lr,
            weight_decay=weight_decay,
            epochs=epochs,
            batch_size=batch_size,
            pos_weight=pos_w,
            patience=patience,
            random_state=random_state + fold_idx,
        )

        va_prob = _predict_numpy(fold_model, X_fold_va_sc)
        oof_proba[va_pos] = va_prob
        m = evaluate_predictions(y_fold_va, va_prob, threshold=0.5)
        m["fold"] = float(fold_idx)
        m["best_epoch"] = float(best_ep)
        fold_metrics.append(m)

    fold_df = pd.DataFrame(fold_metrics)
    return {
        "oof_proba": oof_proba,
        "fold_metrics": fold_df,
        "cv_f1_mean": float(fold_df["f1"].mean()),
        "cv_f1_std": float(fold_df["f1"].std(ddof=0)),
        "cv_roc_auc_mean": float(fold_df["roc_auc"].mean()),
        "cv_precision_mean": float(fold_df["precision"].mean()),
        "cv_recall_mean": float(fold_df["recall"].mean()),
        "cv_pr_auc_mean": float(fold_df["pr_auc"].mean()),
    }


def run_phase8_pytorch(
    data_path: str | Path = DEFAULT_DATA_PATH,
    models_dir: str | Path = MODELS_DIR,
    epochs: int = 100,
    batch_size: int = 512,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    patience: int = 10,
    random_state: int = 42,
) -> dict[str, Any]:
    """Execute Phase 8 end-to-end: 5-fold CV, full training with early stopping, threshold tuning, and persistence."""
    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_data(data_path)
    clean_df, _ = remove_duplicates(raw_df)
    X_train_raw, X_test_raw, y_train, y_test = split_train_test(clean_df, test_size=0.2, random_state=random_state)

    t0 = time.perf_counter()
    cv_out = cross_validate_pytorch(
        X_train_raw,
        y_train,
        n_splits=5,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        patience=patience,
        random_state=random_state,
    )

    # Full training run with internal 80/20 stratified validation split for early stopping
    X_tr_sub, X_val_sub, y_tr_sub, y_val_sub = train_test_split(
        X_train_raw,
        y_train,
        test_size=0.2,
        stratify=y_train,
        random_state=random_state,
    )
    fe_full = FraudFeatureEngineer(cap_amount_quantile=0.999)
    X_tr_fe = fe_full.fit_transform(X_tr_sub)
    X_val_fe = fe_full.transform(X_val_sub)
    X_test_fe = fe_full.transform(X_test_raw)

    scaler_full = StandardScaler()
    X_tr_sc = scaler_full.fit_transform(X_tr_fe)
    X_val_sc = scaler_full.transform(X_val_fe)
    X_test_sc = scaler_full.transform(X_test_fe)

    pos_weight = compute_pos_weight(y_tr_sub)
    final_model, history, early_stop_epoch = train_model(
        X_tr_sc,
        y_tr_sub,
        X_val_sc,
        y_val_sub,
        lr=lr,
        weight_decay=weight_decay,
        epochs=epochs,
        batch_size=batch_size,
        pos_weight=pos_weight,
        patience=patience,
        random_state=random_state,
    )
    elapsed_sec = time.perf_counter() - t0

    oof_proba = cv_out["oof_proba"]
    optimal_threshold, sweep_df = find_optimal_threshold(y_train, oof_proba)
    oof_metrics_opt = evaluate_predictions(y_train, oof_proba, threshold=optimal_threshold)

    test_proba = _predict_numpy(final_model, X_test_sc)
    test_metrics_default = evaluate_predictions(y_test, test_proba, threshold=0.50)
    test_metrics_optimal = evaluate_predictions(y_test, test_proba, threshold=optimal_threshold)

    # Persist PyTorch weights & probabilities for Phases 10-12
    torch.save(final_model.state_dict(), out_dir / "pytorch_fraudnet.pt")
    np.save(out_dir / "pytorch_oof_proba.npy", oof_proba)
    np.save(out_dir / "pytorch_test_proba.npy", test_proba)
    pd.DataFrame(history).to_csv(out_dir / "pytorch_training_history.csv", index=False)

    summary = {
        "model_name": "PyTorch FraudNet",
        "architecture": [int(X_tr_sc.shape[1]), 128, 64, 32, 1],
        "dropout_rates": [0.3, 0.3, 0.2],
        "optimizer": "Adam",
        "learning_rate": lr,
        "weight_decay": weight_decay,
        "batch_size": batch_size,
        "max_epochs": epochs,
        "epochs_trained": len(history),
        "early_stop_epoch": early_stop_epoch,
        "pos_weight": pos_weight,
        "cv_f1_mean_at_0_50": cv_out["cv_f1_mean"],
        "cv_f1_std_at_0_50": cv_out["cv_f1_std"],
        "cv_roc_auc_mean": cv_out["cv_roc_auc_mean"],
        "cv_precision_mean_at_0_50": cv_out["cv_precision_mean"],
        "cv_recall_mean_at_0_50": cv_out["cv_recall_mean"],
        "cv_pr_auc_mean": cv_out["cv_pr_auc_mean"],
        "optimal_threshold": optimal_threshold,
        "oof_f1_at_optimal_threshold": oof_metrics_opt["f1"],
        "test_metrics_default_0_50": test_metrics_default,
        "test_metrics_optimal": test_metrics_optimal,
        "training_time_sec": round(elapsed_sec, 2),
    }
    with open(out_dir / "phase8_pytorch_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return {
        "summary": summary,
        "history": pd.DataFrame(history),
        "fold_metrics": cv_out["fold_metrics"],
        "sweep_df": sweep_df,
        "model": final_model,
        "X_test_sample": X_test_sc[:3].astype(np.float32),
    }


if __name__ == "__main__":
    res = run_phase8_pytorch()
    print(json.dumps(res["summary"], indent=2))
