# FraudShield — Financial Transaction Fraud Detection System

**FraudShield** is an end-to-end classical machine learning fraud detection system that classifies financial transactions as `fraud` or `legitimate`, handles extreme class imbalance (`0.1727%` fraud rate) without data leakage, explains predictions globally and locally with **SHAP**, and serves real-time predictions via **FastAPI** and **Docker**.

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
├── requirements.txt             # Python dependencies
├── data/
│   └── creditcard.csv           # Kaggle Credit Card Fraud Detection dataset (gitignored)
├── notebooks/
│   ├── 01_eda.ipynb             # Exploratory Data Analysis & data quality audit
│   ├── 02_preprocessing.ipynb   # Cleaning, outlier analysis, feature engineering, SMOTE
│   ├── 03_model_training.ipynb  # 5-fold Stratified CV comparison (LR, RF, XGBoost)
│   ├── 04_tuning.ipynb          # GridSearchCV hyperparameter tuning (scoring='f1')
│   ├── 05_evaluation.ipynb      # OOF threshold optimization, ROC, PR Curve, Confusion Matrix
│   └── 06_explainability.ipynb  # Global & local SHAP beeswarm/bar/waterfall plots
├── src/
│   ├── preprocess.py            # Deduplication, FraudFeatureEngineer, scaling, SMOTE helpers
│   ├── train.py                 # Leak-free CV, GridSearchCV tuning & threshold utilities
│   ├── predict.py               # FraudPredictor inference & risk-level mapping
│   └── track_experiments.py     # MLflow experiment, nested GridSearch & artifact logger
├── app/
│   ├── main.py                  # FastAPI service (/health, /predict, /predict/batch)
│   └── Dockerfile               # Container image configuration
├── assets/
│   └── mlflow_dashboard.png     # MLflow experiment comparison UI screenshot
└── models/
    ├── best_model.joblib        # Saved tuned ImbPipeline (Random Forest)
    ├── metadata.json            # Optimal threshold (0.61), feature schema & test metrics
    ├── model_comparison.csv     # Phase 3 model comparison metrics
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

---

## MLflow Experiment Tracking

All baseline experiments, hyperparameter search runs, model artifacts, evaluation plots, and custom operational metrics are tracked under the MLflow experiment **`fraudshield-model-comparison`**:

- **Baseline Comparison Runs (3 runs):** `Logistic_Regression_Baseline`, `Random_Forest_Baseline`, and `XGBoost_Baseline` — logging all estimator hyperparameters, `cv_f1_mean`, `cv_f1_std`, `cv_roc_auc`, `test_precision`, `test_recall`, `test_f1`, `test_roc_auc`, `test_pr_auc`, and `training_time_sec`.
- **Nested `GridSearchCV` Tuning:** Parent run `Random_Forest_GridSearchCV_Tuned` with best hyperparameters + **10 nested child runs** (`rf_grid_rank_01`–`rf_grid_rank_10`) for every grid candidate.
- **Logged Model & Plot Artifacts:** Final tuned pipeline logged via `mlflow.sklearn.log_model()` (`best_model`), alongside `plots/shap_summary.png`, `plots/confusion_matrix.png`, and `plots/roc_curve.png` via `mlflow.log_artifact()`.
- **Custom Metrics:** `optimal_threshold` (`0.61`), `false_positive_count` (`5`), and `false_positive_rate` (`0.00008826`).

### Viewing the MLflow UI

1. Populate the local MLflow tracking store (from the project root):
   ```bash
   python -m src.track_experiments
   ```
2. Start the MLflow tracking UI:
   ```bash
   mlflow ui --host 127.0.0.1 --port 5000
   ```
3. Open **http://127.0.0.1:5000** in your browser and select the **`fraudshield-model-comparison`** experiment.

![MLflow Experiment Comparison Dashboard](assets/mlflow_dashboard.png)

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
