# Credit Card Fraud & Transaction Anomaly Detection

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20Ops%20Console-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://abhijith-credit-card-fraud-detection.streamlit.app/)

An end-to-end fraud detection system trained on the **IEEE-CIS Fraud Detection** dataset (~590k transactions), combining supervised gradient boosting (**XGBoost**) with unsupervised anomaly detection (**Isolation Forest**), **SHAP** explainability, and a **3-tier business triage** interface built in **Gradio**.

## Problem & Business Motivation
Credit card fraud datasets are heavily imbalanced (~3.5% fraud rate) and subject to temporal drift. A single hard binary cutoff forces an expensive tradeoff between catching fraud and blocking legitimate cardholders (false declines).

This project addresses both challenges by:
1. Using a **chronological Train / Validation / Test split** (70% / 15% / 15%) to prevent future data leakage.
2. Blending **XGBoost** (`90%`) with **Isolation Forest** (`10%`) to capture both known fraud patterns and out-of-distribution anomalies.
3. Replacing a single binary cutoff with a **3-tier decision engine** (`Approve` / `Review via OTP` / `Decline`).

---

## Dataset & Split
- **Source:** [IEEE-CIS Fraud Detection (Kaggle)](https://www.kaggle.com/c/ieee-fraud-detection)
- **Feature Space:** 365 cleaned and engineered features (including card frequency proxies such as `card1_freq`, email domain mismatch flags, and transaction timing features).
- **Chronological Split:**
  - **Train:** 413,378 rows (3.52% fraud)
  - **Validation:** 88,581 rows (3.43% fraud)
  - **Test:** 88,581 rows (3.48% fraud)
- **Data Note:** Raw Kaggle CSVs (`train_transaction.csv`, `train_identity.csv`) are excluded via `.gitignore` due to GitHub's 100 MB file limit. Download them from Kaggle to re-run the notebook; `app.py` runs out of the box using the pre-trained models and stratified test sample in `artifacts/`.
---

## Model Performance (Chronological Test Set)

| Model | PR-AUC | ROC-AUC | Recall | False Positive Rate | False Positives |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression** (Baseline, @ 0.50) | 0.2150 | 0.8317 | 0.8411 | 36.49% | 31,201 |
| **XGBoost** (1,000 trees, @ 0.50) | **0.5025** | 0.8939 | 0.5984 | 4.76% | 4,068 |
| **Hybrid (XGB + IsoForest)** (@ 0.6748 val F1) | 0.4985 | **0.8961** | 0.4415 | **1.29%** | **1,102** |

*Compared to the Logistic Regression baseline, the tuned Hybrid model more than doubles PR-AUC (`0.2150 → 0.4985`) and cuts false declines by **96.5%** (`31,201 → 1,102`).*

---

## 3-Tier Business Triage Results (Test Set)

Thresholds tuned on the validation set (`Review >= 0.35`, `Decline >= 0.6748`):

| Decision Tier | Action | Volume (% Traffic) | Frauds Caught | Tier Fraud Rate |
|---|---|---:|---:|---:|
| **Approve** (`< 0.35`) | Frictionless approval | 79,775 (90.1%) | 979 missed | 1.23% |
| **Review** (`0.35 – 0.67`) | Step-up OTP / 3DS check | 6,343 (7.2%) | 743 flagged | 11.71% (~3.4x base) |
| **Decline** (`>= 0.67`) | Hard block + fraud alert | 2,463 (2.8%) | 1,361 blocked | 55.26% (~16x base) |

- **90.1%** of transactions clear with zero customer friction.
- **Combined Fraud Capture (Review + Decline):** **68.2%** (`2,104 / 3,083` frauds) while hard-declining only **1.29%** of legitimate transactions.

---

## Key Risk Drivers (SHAP Explainability)
Global SHAP analysis on the held-out test set highlights intuitive risk signals:
- **`card1_freq` (Engineered Feature — Top 4):** Frequent, established cards push risk strongly down; rare or unseen cards cluster toward higher risk.
- **`TransactionAmt`:** Higher transaction amounts increase predicted fraud risk.
- **`C1`, `C13`, `C14`, `D1`:** Account counting and card-age proxies separate established cardholder behavior from anomalous bursts.
- **`V258`, `V70`, `card6`:** High-signal Vesta features and credit/debit card-type splits.

---

## Project Structure

```text
credit-card-fraud-detection/
├── fraud_detection_pipeline.ipynb   # EDA, chronological split, modeling, SHAP, artifact export
├── app.py                           # Gradio 3-tier fraud triage web app
├── requirements.txt                 # Python dependencies
├── .gitignore
├── README.md
└── artifacts/
    ├── xgb_model.json               # Trained XGBoost model
    ├── iso_forest.pkl               # Trained Isolation Forest
    ├── scaler.pkl                   # Fitted StandardScaler
    ├── metadata.json                # Feature list, medians, weights & thresholds
    └── sample_transactions.csv      # Stratified 30-row demo set (10 Approve / 10 Review / 10 Decline)
