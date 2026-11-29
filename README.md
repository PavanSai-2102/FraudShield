# FraudShield — Financial Transaction Fraud Detection System

[![Weights & Biases](https://img.shields.io/badge/Weights_%26_Biases-fraudshield--model--comparison-FFBE00?logo=weightsandbiases&logoColor=black)](https://wandb.ai)
[![MLflow](https://img.shields.io/badge/MLflow-fraudshield--model--comparison-0194E2?logo=mlflow&logoColor=white)](#experiment-tracking-mlflow--weights--biases)
[![Live API](https://img.shields.io/badge/Live_API-fraudshield--api-00C853?logo=render&logoColor=white)](https://fraudshield-api-2496.onrender.com/health)

**FraudShield** is an end-to-end machine learning & deep learning fraud detection system that classifies financial transactions as `fraud` or `legitimate`, handles extreme class imbalance (`0.1727%` fraud rate) without data leakage, benchmarks classical supervised, PyTorch MLP, unsupervised anomaly detectors, and stacking ensembles, explains predictions globally and locally with **SHAP**, and serves real-time predictions via **FastAPI** and **Docker**.

---

## Architecture & Pipeline Overview

```text
Raw CSV (284,807 rows)
   └─► Deduplication (1,081 exact duplicates removed -> 283,726 rows)
         └─► Stratified 80/20 Split (Train: 226,980 | Held-Out Test: 56,746)
               └─► ImbPipeline (Leak-Free inside every CV fold & final fit):
                     1. FraudFeatureEngineer (median impute, 99.9th pct Amount cap, 9 engineered features -> 39 features)
                     2. StandardScaler (fit on train fold only)
                     3. SMOTE (oversamples minority class inside training folds only)
                     4. Classifier (Logistic Regression / Random Forest / XGBoost)
                           └─► OOF Threshold Optimization (t* = 0.61) -> SHAP -> FastAPI + Docker
```

---

## Project Structure

```text
FraudShield/
├── README.md                    # Project documentation & API usage
├── render.yaml                  # Render.com Blueprint deployment config
├── requirements.txt             # Full project Python dependencies
├── data/
│   └── creditcard.csv           # Kaggle Credit Card Fraud Detection dataset (gitignored)
├── notebooks/
│   ├── 01_eda.ipynb             # Exploratory Data Analysis & data quality audit
│   ├── 02_preprocessing.ipynb   # Cleaning, outlier analysis, feature engineering, SMOTE
│   ├── 03_model_training.ipynb  # 5-fold Stratified CV comparison (LR, RF, XGBoost)
│   ├── 04_tuning.ipynb          # GridSearchCV hyperparameter tuning (scoring='f1')
│   ├── 05_evaluation.ipynb      # OOF threshold optimization, ROC, PR Curve, Confusion Matrix
│   ├── 06_explainability.ipynb  # Global & local SHAP beeswarm/bar/waterfall plots
│   ├── 07_pytorch_model.ipynb   # Phase 8: PyTorch FraudNet (class-weighted BCEWithLogitsLoss, 5-fold CV)
│   ├── 08_unsupervised.ipynb    # Phase 9: Isolation Forest, DBSCAN, LOF anomaly baselines
│   ├── 09_evaluation_suite.ipynb# Phase 10: Unified ModelEvaluator, ROC/PR overlays, FP/FN error analysis
│   ├── 10_ensemble_stacking.ipynb# Phase 11: Two-level StackedEnsemble (LR meta-learner)
│   ├── 11_wandb_tracking.ipynb  # Phase 12: Weights & Biases tables, curves & artifact lineage
│   └── 12_feature_selection.ipynb# Phase 14: SHAP-based feature selection & retraining
├── src/
│   ├── preprocess.py            # Deduplication, FraudFeatureEngineer, scaling, SMOTE helpers
│   ├── train.py                 # Leak-free CV, GridSearchCV tuning & threshold utilities
│   ├── predict.py               # FraudPredictor inference & risk-level mapping
│   ├── track_experiments.py     # MLflow experiment, nested GridSearch & artifact logger
│   ├── pytorch_model.py         # FraudNet, FraudDataset, training & 5-fold CV utilities
│   ├── unsupervised.py          # Isolation Forest, DBSCAN, LOF pipelines
│   ├── evaluate.py              # ModelEvaluator class (CM, ROC, PR, thresholds, metrics)
│   ├── ensemble.py              # StackedEnsemble & averaging/voting baselines
│   └── wandb_tracker.py         # WandBTracker & artifact versioning
├── app/
│   ├── main.py                  # FastAPI service (/health, /predict, /predict/batch)
│   ├── requirements.txt         # Slim API runtime dependencies for Render/Docker
│   └── Dockerfile               # Container image configuration (dynamic $PORT)
├── assets/
│   ├── mlflow_dashboard.png     # MLflow experiment comparison UI screenshot
│   ├── confusion_matrix_*.png   # Per-model count & normalized confusion matrices
│   ├── roc_curves_comparison.png# Multi-model overlay ROC curves
│   ├── pr_curves_comparison.png # Multi-model overlay Precision-Recall curves
│   └── error_analysis_*.png     # False Positive & False Negative pattern plots
└── models/
    ├── best_model.joblib        # Saved tuned ImbPipeline (Random Forest)
    ├── pytorch_fraudnet.pt      # Saved PyTorch FraudNet state_dict
    ├── metadata.json            # Optimal threshold (0.61), feature schema & test metrics
    ├── shap_feature_importance.csv# Full SHAP feature importance ranking
    ├── feature_selection_comparison.json# Before vs after SHAP feature selection metrics
    ├── model_comparison_master.csv# Master comparison table across all models
    └── phase4_tuning_results.csv# GridSearchCV candidate leaderboard
```

---

## Setup & Installation

1. **Dataset:** Download the Kaggle [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) dataset and place `creditcard.csv` inside `data/creditcard.csv`.
2. **Environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
   *(macOS users running XGBoost also need OpenMP runtime: `brew install libomp`.)*

---

## Model Results

### Phase 3: 5-Fold Stratified Cross-Validation & Test Comparison (`t = 0.50`)

| Model | CV F1 (Mean ± Std) | CV ROC-AUC | Test Precision | Test Recall | Test F1 | Test ROC-AUC | Test PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest** | **0.8541 ± 0.0299** | 0.9694 | 0.9221 | 0.7474 | **0.8256** | 0.9486 | 0.8148 |
| **XGBoost** | 0.8315 ± 0.0216 | 0.9765 | 0.8105 | 0.8105 | 0.8105 | 0.9649 | 0.8205 |
| **Logistic Regression** | 0.0994 ± 0.0074 | 0.9800 | 0.0491 | 0.8737 | 0.0930 | 0.9730 | 0.6739 |

### Phase 4 & Phase 5: Tuned Random Forest Evaluation (`GridSearchCV` + OOF Threshold Tuning)

- **Best Hyperparameters (`GridSearchCV`, `scoring='f1'`, 5-fold CV):** `n_estimators=100`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1` (`CV F1 = 0.8541`).
- **OOF Threshold Optimization (Training Set Only):** Sweeping `0.01`–`0.99` on out-of-fold probabilities raised OOF F1 from `0.8532` (`t = 0.50`) to **`0.8588`** (`t* = 0.61`).
- **Held-Out Test Set (`56,746` rows, `95` frauds):**

| Threshold | Precision | Recall | F1 Score | ROC-AUC | PR-AUC | TP | FP | FN | TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Default (`0.50`) | 0.9221 | 0.7474 | 0.8256 | 0.9486 | 0.8148 | 71 | 6 | 24 | 56,645 |
| **Optimized (`0.61`)** | **0.9333** | 0.7368 | 0.8235 | 0.9486 | 0.8148 | 70 | **5** | 25 | 56,646 |

At the optimized `0.61` threshold, FraudShield achieves **93.33% precision** with only **5 false positives** across `56,651` legitimate transactions (`0.0088%` false positive rate).

### Phase 6: SHAP Explainability Highlights

- **Top Global Drivers (`Mean |SHAP Value|`):** `V14` (`0.0627`), `V12` (`0.0570`), engineered `v12_x_v14` (`0.0552`), `V10` (`0.0503`), `V4` (`0.0493`), `V11` (`0.0416`), `V3` (`0.0353`), `V17` (`0.0316`), engineered `log_amount_x_v14` (`0.0277`), and engineered `v14_x_v17` (`0.0251`).
- Local SHAP waterfall plots in [notebooks/06_explainability.ipynb](notebooks/06_explainability.ipynb) explain individual True Positive, False Positive, and True Negative decisions for compliance analyst review.

### Phases 8–11: Deep Learning, Unsupervised Baselines, Evaluation Suite & Stacking

| Model | Type | CV / OOF F1 | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| **XGBoost (`t* = 0.94`)** | Supervised | 0.8315 | **0.9600** | 0.7579 | **0.8471** | 0.9649 |
| **Stacked Ensemble (Passthrough, `t* = 0.31`)** | Ensemble | 0.8450 | 0.9359 | 0.7684 | 0.8439 | 0.9662 |
| **Majority Voting Ensemble** | Ensemble | — | 0.9467 | 0.7474 | 0.8353 | — |
| **Random Forest (`t = 0.50` / `t* = 0.61`)** | Supervised | 0.8541 | 0.9221 / 0.9333 | 0.7474 / 0.7368 | 0.8256 / 0.8235 | 0.9486 |
| **Stacked Ensemble (LR Meta, `t* = 0.73`)** | Ensemble | **0.8641** | 0.9452 | 0.7263 | 0.8214 | **0.9740** |
| **Simple Average Ensemble** | Ensemble | — | 0.9452 | 0.7263 | 0.8214 | 0.9740 |
| **PyTorch FraudNet (`t* = 0.99`)** | Supervised | 0.3524 (@0.50) / 0.7873 (OOF opt) | 0.7957 | 0.7789 | 0.7872 | 0.9495 |
| **LOF (`novelty=True`, `t* = 0.21`)** | Unsupervised | — | 0.6824 | 0.6105 | 0.6444 | 0.9467 |
| **Logistic Regression (`t* = 0.99`)** | Supervised | 0.0994 (@0.50) | 0.5068 | 0.7895 | 0.6173 | 0.9730 |
| **Isolation Forest (`t* = 0.74`)** | Unsupervised | — | 0.1954 | 0.3579 | 0.2528 | 0.9407 |
| **DBSCAN (`3D PCA`, `eps=0.5128`)** | Unsupervised | — | 0.1394 | 0.7789 | 0.2364 | — |

- **Key Analytical Findings:**
  - **Tree Ensembles vs Deep Learning:** Gradient-boosted/bagged trees (**XGBoost**, **Random Forest**) outperform **PyTorch `FraudNet`** on structured PCA tabular features with `378` minority training examples, while `FraudNet` remains competitive (`0.7872` Test F1) after OOF threshold calibration offsets `pos_weight ≈ 600`.
  - **Stacking Ensemble:** Pure two-level stacking (`passthrough=False`) achieved the highest **OOF F1 (`0.8641`)** and **Test ROC-AUC (`0.9740`) / PR-AUC (`0.8283`)** with only `4` false positives.
  - **Unsupervised Baselines:** **LOF** reached `0.6444` Test F1 and `0.9467` ROC-AUC using legitimate-only training data, illustrating how density-based anomaly detectors complement supervised models for zero-day fraud detection.

![ROC Curves Comparison](assets/roc_curves_comparison.png)
![Precision-Recall Curves Comparison](assets/pr_curves_comparison.png)

### Phase 14: SHAP-Based Feature Selection (`39` → `28` Features)

Using cumulative global SHAP importance (`<= 95%` cutoff in [notebooks/06_explainability.ipynb](notebooks/06_explainability.ipynb)), `28` of `39` features (retaining `8` of `9` engineered features) were selected and retrained with `GridSearchCV` in [notebooks/12_feature_selection.ipynb](notebooks/12_feature_selection.ipynb):

| Feature Set | Features | CV F1 | Test F1 (`@0.50`) | Test F1 (Opt) | Test Precision (Opt) | Test Recall (Opt) | ROC-AUC | Batch Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full Random Forest (`t*=0.61`) | 39 | **0.8541** | 0.8256 | **0.8235** | **0.9333** | 0.7368 | **0.9486** | 46.63 ms |
| **SHAP Top-28 (`t*=0.57`)** | **28** | 0.8522 | **0.8276** | 0.8140 | 0.9091 | 0.7368 | 0.9332 | **44.54 ms** |

SHAP-based feature selection reduced dimensionality by `28.2%` (`39` → `28`) and `GridSearchCV` runtime by `22.7%` (`1532.9s` → `1185.0s`), slightly improved default-threshold Test F1 (`0.8256` → `0.8276`), and preserved identical fraud recall (`0.7368`) with minimal impact at the tuned threshold (`0.8235` → `0.8140`).

---

## Experiment Tracking (MLflow & Weights & Biases)

### 1. MLflow (`fraudshield-model-comparison`)

All baseline runs, nested `GridSearchCV` tuning candidates, PyTorch `FraudNet`, unsupervised baselines (`Isolation Forest`, `LOF`, `DBSCAN`), `Stacked_Ensemble`, and `Random_Forest_SHAP_Top_28` (`20` total runs) are tracked under **`fraudshield-model-comparison`**:

- **Model & Plot Artifacts:** Tuned sklearn pipeline (`mlflow.sklearn.log_model()`), PyTorch model (`mlflow.pytorch.log_model()`), SHAP summary, confusion matrices, ROC/PR overlays, error analysis JSON, and training loss/F1 curves.
- **Custom Operational Metrics:** `optimal_threshold`, `false_positive_count`, `false_positive_rate`, `eval_tpr`, `eval_tnr`, `eval_fpr`, `eval_fnr`, `eval_ppv`, `eval_npv`, `eval_mae`.

```bash
python -m src.track_experiments
mlflow ui --host 127.0.0.1 --port 5000
```
Open **http://127.0.0.1:5000** and select **`fraudshield-model-comparison`**.

![MLflow Experiment Comparison Dashboard](assets/mlflow_dashboard.png)

### 2. Weights & Biases (`fraudshield-model-comparison`)

`src/wandb_tracker.py` (`WandBTracker` & `log_all_models()`) logs:
- **GridSearchCV Sweep Group (`gridsearch-rf-sweep`):** All 10 Random Forest hyperparameter candidates.
- **Per-Epoch PyTorch Convergence:** `train_loss`, `val_loss`, `val_f1`, `val_precision`, `val_recall`, `lr`, and `early_stop_epoch`.
- **Interactive Dashboard & Artifact Lineage:** `wandb.Table` (`model_comparison`), bar/scatter comparison charts, Phase 10 evaluation plots, versioned `best-fraud-model` artifact (`models/best_model.joblib`, `models/metadata.json`), and the SHA-256 dataset fingerprint of `data/creditcard.csv` (`76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`).

To sync offline W&B runs to your W&B cloud dashboard:
```bash
wandb login
python -m src.wandb_tracker
wandb sync wandb/offline-run-*
```

---

## Running the Prediction API

### Option 1: Local Uvicorn Server
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Option 2: Docker Container
```bash
docker build -f app/Dockerfile -t fraudshield-api .
docker run -p 8000:8000 fraudshield-api
```

### Option 3: Live API (Render)
The API is deployed on Render's free tier via [render.yaml](render.yaml):

**Base URL:** `https://fraudshield-api-2496.onrender.com`

> **Note:** Render's free tier spins down after 15 minutes of inactivity. The first request after idle may take 30–60 seconds to cold-start.

```bash
# Health check
curl https://fraudshield-api-2496.onrender.com/health

# Predict
curl -X POST https://fraudshield-api-2496.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"Time": 74159.0, "V1": -1.548788, "V2": 1.808698, "V3": -0.953509, "V4": 2.213085, "V5": -2.015728, "V6": -0.913457, "V7": -2.356013, "V8": 1.197169, "V9": -1.678374, "V10": -3.53865, "V11": 3.10209, "V12": -3.993373, "V13": -1.937411, "V14": -3.822894, "V15": 0.83097, "V16": -2.475359, "V17": -5.211875, "V18": -0.413872, "V19": 0.933262, "V20": 0.390786, "V21": 0.855138, "V22": 0.774745, "V23": 0.059037, "V24": 0.3432, "V25": -0.468938, "V26": -0.278338, "V27": 0.625922, "V28": 0.395573, "Amount": 76.94}'
```

---

## Example API Calls & Verified Responses

### 1. Health Check (`GET /health`)
```bash
curl http://localhost:8000/health
```
**Response:**
```json
{
  "status": "ok",
  "model": "Random Forest",
  "optimal_threshold": 0.61
}
```

### 2. Flagged Fraudulent Transaction (`POST /predict`)
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Time": 74159.0,
    "V1": -1.548788, "V2": 1.808698, "V3": -0.953509, "V4": 2.213085,
    "V5": -2.015728, "V6": -0.913457, "V7": -2.356013, "V8": 1.197169,
    "V9": -1.678374, "V10": -3.53865, "V11": 3.10209, "V12": -3.993373,
    "V13": -1.937411, "V14": -3.822894, "V15": 0.83097, "V16": -2.475359,
    "V17": -5.211875, "V18": -0.413872, "V19": 0.933262, "V20": 0.390786,
    "V21": 0.855138, "V22": 0.774745, "V23": 0.059037, "V24": 0.3432,
    "V25": -0.468938, "V26": -0.278338, "V27": 0.625922, "V28": 0.395573,
    "Amount": 76.94
  }'
```
**Response:**
```json
{
  "prediction": "fraud",
  "fraud_probability": 1.0,
  "risk_level": "high"
}
```

### 3. Legitimate Transaction (`POST /predict`)
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Time": 61290.0,
    "V1": 1.228821, "V2": -0.063408, "V3": 0.274145, "V4": 0.647465,
    "V5": -0.048135, "V6": 0.372073, "V7": -0.224231, "V8": 0.079939,
    "V9": 0.640759, "V10": -0.273054, "V11": -1.252728, "V12": 0.465079,
    "V13": 0.400502, "V14": -0.292842, "V15": -0.101774, "V16": -0.399836,
    "V17": 0.034336, "V18": -0.78355, "V19": 0.141345, "V20": -0.096566,
    "V21": -0.129554, "V22": -0.083779, "V23": -0.151661, "V24": -0.700372,
    "V25": 0.59855, "V26": 0.491409, "V27": 0.002989, "V28": 0.001782,
    "Amount": 11.5
  }'
```
**Response:**
```json
{
  "prediction": "legitimate",
  "fraud_probability": 0.0,
  "risk_level": "low"
}
```

### 4. Batch Prediction (`POST /predict/batch`)
Send `{"transactions": [<tx1>, <tx2>, ...]}` (1 to 1,000 items) to receive `{"predictions": [...]}` in input order.
