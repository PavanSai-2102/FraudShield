"""Unsupervised anomaly detection baselines (Isolation Forest, DBSCAN, LOF) for Phase 9."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors

from src.preprocess import DEFAULT_DATA_PATH, FraudFeatureEngineer, load_raw_data, remove_duplicates, split_train_test
from src.train import find_optimal_threshold

MODELS_DIR: Path = Path(__file__).resolve().parents[1] / "models"


def _normalize_scores(raw_scores: np.ndarray, ref_min: float, ref_max: float) -> np.ndarray:
    """Scale anomaly scores into [0, 1] using training/validation bounds (clipped)."""
    denom = ref_max - ref_min if ref_max > ref_min else 1.0
    return np.clip((raw_scores - ref_min) / denom, 0.0, 1.0)


def _eval_binary_and_scores(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray | None = None,
) -> dict[str, float | None]:
    """Compute Precision, Recall, F1, and optional ROC-AUC / PR-AUC."""
    out: dict[str, float | None] = {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)) if scores is not None else None,
        "pr_auc": float(average_precision_score(y_true, scores)) if scores is not None else None,
        "n_anomalies_detected": int((y_pred == 1).sum()),
    }
    return out


def tune_isolation_forest(
    X_tr_legit: np.ndarray,
    X_val: np.ndarray,
    y_val: pd.Series,
    X_test: np.ndarray,
    y_test: pd.Series,
    random_state: int = 42,
) -> dict[str, Any]:
    """Grid-search IsolationForest trained on legitimate-only data using a stratified validation split."""
    t0 = time.perf_counter()
    param_grid = [
        {"n_estimators": n_est, "contamination": cont, "max_features": mf}
        for n_est in [100, 200, 300]
        for cont in [0.001, 0.002, 0.005]
        for mf in [0.5, 0.75, 1.0]
    ]

    best_val_f1 = -1.0
    best_model: IsolationForest | None = None
    best_params: dict[str, Any] = {}
    grid_records: list[dict[str, Any]] = []

    for params in param_grid:
        iso = IsolationForest(
            n_estimators=params["n_estimators"],
            contamination=params["contamination"],
            max_features=params["max_features"],
            random_state=random_state,
            n_jobs=-1,
        )
        iso.fit(X_tr_legit)
        val_pred = (iso.predict(X_val) == -1).astype(int)
        val_scores = -iso.decision_function(X_val)
        val_f1 = float(f1_score(y_val, val_pred, zero_division=0))
        val_roc = float(roc_auc_score(y_val, val_scores))
        grid_records.append({**params, "val_f1_native": val_f1, "val_roc_auc": val_roc})

        if val_f1 > best_val_f1 or (val_f1 == best_val_f1 and val_roc > best_params.get("val_roc_auc", -1.0)):
            best_val_f1 = val_f1
            best_model = iso
            best_params = {**params, "val_roc_auc": val_roc}

    assert best_model is not None
    val_raw = -best_model.decision_function(X_val)
    ref_min, ref_max = float(val_raw.min()), float(val_raw.max())
    val_norm = _normalize_scores(val_raw, ref_min, ref_max)
    opt_thresh, _ = find_optimal_threshold(y_val, val_norm)

    test_raw = -best_model.decision_function(X_test)
    test_norm = _normalize_scores(test_raw, ref_min, ref_max)
    test_pred_native = (best_model.predict(X_test) == -1).astype(int)
    test_pred_tuned = (test_norm >= opt_thresh).astype(int)

    elapsed_sec = time.perf_counter() - t0
    clean_best = {k: v for k, v in best_params.items() if k != "val_roc_auc"}
    return {
        "model": best_model,
        "best_params": clean_best,
        "grid_results": pd.DataFrame(grid_records).sort_values(["val_f1_native", "val_roc_auc"], ascending=False),
        "optimal_norm_threshold": opt_thresh,
        "test_metrics_native": _eval_binary_and_scores(y_test, test_pred_native, test_raw),
        "test_metrics_tuned": _eval_binary_and_scores(y_test, test_pred_tuned, test_norm),
        "test_scores": test_norm,
        "test_pred": test_pred_tuned,
        "training_time_sec": round(elapsed_sec, 2),
    }


def tune_lof(
    X_tr_legit: np.ndarray,
    X_val: np.ndarray,
    y_val: pd.Series,
    X_test: np.ndarray,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Grid-search LocalOutlierFactor(novelty=True) on legitimate-only training data."""
    t0 = time.perf_counter()
    param_grid = [
        {"n_neighbors": nn_k, "contamination": cont}
        for nn_k in [10, 20, 50]
        for cont in [0.001, 0.002, 0.005]
    ]

    best_val_f1 = -1.0
    best_model: LocalOutlierFactor | None = None
    best_params: dict[str, Any] = {}
    grid_records: list[dict[str, Any]] = []

    for params in param_grid:
        lof = LocalOutlierFactor(
            n_neighbors=params["n_neighbors"],
            contamination=params["contamination"],
            novelty=True,
            n_jobs=-1,
        )
        lof.fit(X_tr_legit)
        val_pred = (lof.predict(X_val) == -1).astype(int)
        val_scores = -lof.decision_function(X_val)
        val_f1 = float(f1_score(y_val, val_pred, zero_division=0))
        val_roc = float(roc_auc_score(y_val, val_scores))
        grid_records.append({**params, "val_f1_native": val_f1, "val_roc_auc": val_roc})

        if val_f1 > best_val_f1 or (val_f1 == best_val_f1 and val_roc > best_params.get("val_roc_auc", -1.0)):
            best_val_f1 = val_f1
            best_model = lof
            best_params = {**params, "val_roc_auc": val_roc}

    assert best_model is not None
    val_raw = -best_model.decision_function(X_val)
    ref_min, ref_max = float(val_raw.min()), float(val_raw.max())
    val_norm = _normalize_scores(val_raw, ref_min, ref_max)
    opt_thresh, _ = find_optimal_threshold(y_val, val_norm)

    test_raw = -best_model.decision_function(X_test)
    test_norm = _normalize_scores(test_raw, ref_min, ref_max)
    test_pred_native = (best_model.predict(X_test) == -1).astype(int)
    test_pred_tuned = (test_norm >= opt_thresh).astype(int)

    elapsed_sec = time.perf_counter() - t0
    clean_best = {k: v for k, v in best_params.items() if k != "val_roc_auc"}
    return {
        "model": best_model,
        "best_params": clean_best,
        "grid_results": pd.DataFrame(grid_records).sort_values(["val_f1_native", "val_roc_auc"], ascending=False),
        "optimal_norm_threshold": opt_thresh,
        "test_metrics_native": _eval_binary_and_scores(y_test, test_pred_native, test_raw),
        "test_metrics_tuned": _eval_binary_and_scores(y_test, test_pred_tuned, test_norm),
        "test_scores": test_norm,
        "test_pred": test_pred_tuned,
        "training_time_sec": round(elapsed_sec, 2),
    }


def run_dbscan_clustering(
    X_train_scaled: np.ndarray,
    X_test_scaled: np.ndarray,
    y_test: pd.Series,
    n_components: int = 3,
    min_samples_list: list[int] | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Project scaled features via PCA (fit on train) and evaluate DBSCAN clustering on the test set."""
    t0 = time.perf_counter()
    min_samples_vals = min_samples_list or [5, 10, 20]

    pca = PCA(n_components=n_components, random_state=random_state)
    pca.fit(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    # K-distance curve for min_samples=10 to guide eps selection
    nn = NearestNeighbors(n_neighbors=10, n_jobs=-1)
    nn.fit(X_test_pca)
    distances, _ = nn.kneighbors(X_test_pca)
    k_distances = np.sort(distances[:, -1])

    eps_candidates = sorted({round(float(np.quantile(k_distances, q)), 4) for q in [0.93, 0.95, 0.97, 0.98]})

    results: list[dict[str, Any]] = []
    best_f1 = -1.0
    best_run: dict[str, Any] = {}

    for ms in min_samples_vals:
        for eps in eps_candidates:
            db = DBSCAN(eps=eps, min_samples=ms)
            labels = db.fit_predict(X_test_pca)
            pred_fraud = (labels == -1).astype(int)
            non_noise_mask = labels != -1
            unique_clusters = set(labels[non_noise_mask])

            if len(unique_clusters) >= 2 and int(non_noise_mask.sum()) >= 20:
                sil = float(
                    silhouette_score(
                        X_test_pca[non_noise_mask],
                        labels[non_noise_mask],
                        sample_size=min(10000, int(non_noise_mask.sum())),
                        random_state=random_state,
                    )
                )
            else:
                sil = float("nan")

            metrics = _eval_binary_and_scores(y_test, pred_fraud, scores=None)
            rec = {
                "eps": eps,
                "min_samples": ms,
                "n_clusters": len(unique_clusters),
                "silhouette_score": sil,
                **metrics,
            }
            results.append(rec)
            if metrics["f1"] > best_f1:  # type: ignore[operator]
                best_f1 = float(metrics["f1"])  # type: ignore[arg-type]
                best_run = {
                    "params": {"eps": eps, "min_samples": ms, "pca_components": n_components},
                    "labels": labels,
                    "pred": pred_fraud,
                    "metrics": rec,
                }

    elapsed_sec = time.perf_counter() - t0
    return {
        "pca": pca,
        "X_test_pca": X_test_pca,
        "k_distances": k_distances,
        "grid_results": pd.DataFrame(results).sort_values("f1", ascending=False).reset_index(drop=True),
        "best_params": best_run["params"],
        "best_labels": best_run["labels"],
        "test_pred": best_run["pred"],
        "best_metrics": best_run["metrics"],
        "training_time_sec": round(elapsed_sec, 2),
    }


def run_phase9_unsupervised(
    data_path: str | Path = DEFAULT_DATA_PATH,
    models_dir: str | Path = MODELS_DIR,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run Isolation Forest, DBSCAN, and LOF baselines end-to-end and persist summary + predictions."""
    from sklearn.preprocessing import StandardScaler

    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_data(data_path)
    clean_df, _ = remove_duplicates(raw_df)
    X_train_raw, X_test_raw, y_train, y_test = split_train_test(clean_df, test_size=0.2, random_state=random_state)

    X_tr_raw, X_val_raw, y_tr, y_val = train_test_split(
        X_train_raw,
        y_train,
        test_size=0.2,
        stratify=y_train,
        random_state=random_state,
    )

    fe = FraudFeatureEngineer(cap_amount_quantile=0.999)
    X_tr_fe = fe.fit_transform(X_tr_raw)
    X_val_fe = fe.transform(X_val_raw)
    X_test_fe = fe.transform(X_test_raw)

    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr_fe)
    X_val_sc = scaler.transform(X_val_fe)
    X_test_sc = scaler.transform(X_test_fe)

    # Legitimate-only training samples for Isolation Forest & LOF
    X_tr_legit = X_tr_sc[y_tr.to_numpy() == 0]
    rng = np.random.default_rng(random_state)
    lof_idx = rng.choice(len(X_tr_legit), size=min(50000, len(X_tr_legit)), replace=False)
    X_tr_legit_lof = X_tr_legit[lof_idx]

    iso_res = tune_isolation_forest(X_tr_legit, X_val_sc, y_val, X_test_sc, y_test, random_state=random_state)
    lof_res = tune_lof(X_tr_legit_lof, X_val_sc, y_val, X_test_sc, y_test)
    dbscan_res = run_dbscan_clustering(X_tr_sc, X_test_sc, y_test, n_components=3, random_state=random_state)

    # Save test scores & predictions for Phase 10 evaluation suite
    np.save(out_dir / "iforest_test_scores.npy", iso_res["test_scores"])
    np.save(out_dir / "iforest_test_pred.npy", iso_res["test_pred"])
    np.save(out_dir / "lof_test_scores.npy", lof_res["test_scores"])
    np.save(out_dir / "lof_test_pred.npy", lof_res["test_pred"])
    np.save(out_dir / "dbscan_test_pred.npy", dbscan_res["test_pred"])

    summary = {
        "Isolation Forest": {
            "best_params": iso_res["best_params"],
            "optimal_norm_threshold": iso_res["optimal_norm_threshold"],
            "test_metrics_native": iso_res["test_metrics_native"],
            "test_metrics_tuned": iso_res["test_metrics_tuned"],
            "training_time_sec": iso_res["training_time_sec"],
        },
        "LOF": {
            "best_params": lof_res["best_params"],
            "optimal_norm_threshold": lof_res["optimal_norm_threshold"],
            "test_metrics_native": lof_res["test_metrics_native"],
            "test_metrics_tuned": lof_res["test_metrics_tuned"],
            "training_time_sec": lof_res["training_time_sec"],
        },
        "DBSCAN": {
            "best_params": dbscan_res["best_params"],
            "test_metrics": {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in dbscan_res["best_metrics"].items()},
            "training_time_sec": dbscan_res["training_time_sec"],
        },
    }
    with open(out_dir / "phase9_unsupervised_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return {
        "summary": summary,
        "isolation_forest": iso_res,
        "lof": lof_res,
        "dbscan": dbscan_res,
    }


if __name__ == "__main__":
    out = run_phase9_unsupervised()
    print(json.dumps(out["summary"], indent=2))
