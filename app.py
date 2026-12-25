import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import gradio as gr
from xgboost import XGBClassifier

ARTIFACTS_DIR = Path("artifacts")

# Load models and metadata
xgb_model = XGBClassifier()
xgb_model.load_model(ARTIFACTS_DIR / "xgb_model.json")

iso_model = joblib.load(ARTIFACTS_DIR / "iso_forest.pkl")
scaler = joblib.load(ARTIFACTS_DIR / "scaler.pkl")

with open(ARTIFACTS_DIR / "metadata.json", "r") as f:
    meta = json.load(f)

FEATURE_COLS = meta["feature_cols"]
TRAIN_MEDIANS = meta["train_medians"]
REVIEW_THRESH = meta["review_thresh"]
DECLINE_THRESH = meta["decline_thresh"]
XGB_WEIGHT = meta["xgb_weight"]
ISO_WEIGHT = meta["iso_weight"]

samples_df = pd.read_csv(ARTIFACTS_DIR / "sample_transactions.csv")


def score_dataframe(df_row: pd.DataFrame):
    X = df_row.reindex(columns=FEATURE_COLS)
    for col in FEATURE_COLS:
        if pd.isna(X[col].iloc[0]):
            X[col] = TRAIN_MEDIANS.get(col, 0.0)

    xgb_prob = float(xgb_model.predict_proba(X)[0, 1])

    X_sc = scaler.transform(X)
    raw_iso = float(-iso_model.decision_function(X_sc)[0])
    # Rough normalization for single-row inference (centered around typical decision_function range)
    iso_score = float(np.clip((raw_iso + 0.25) / 0.50, 0.0, 1.0))

    hybrid_score = XGB_WEIGHT * xgb_prob + ISO_WEIGHT * iso_score

    if hybrid_score >= DECLINE_THRESH:
        decision = "DECLINE (High Risk)"
        action = "Hard block transaction and trigger fraud alert."
    elif hybrid_score >= REVIEW_THRESH:
        decision = "REVIEW (Medium Risk)"
        action = "Step-up authentication (OTP / 3DS) before approving."
    else:
        decision = "APPROVE (Low Risk)"
        action = "Frictionless approval."

    return {
        "decision": decision,
        "action": action,
        "hybrid_score": round(hybrid_score, 4),
        "xgb_prob": round(xgb_prob, 4),
        "iso_score": round(iso_score, 4),
    }


def predict_sample(row_idx: int):
    idx = int(np.clip(row_idx, 0, len(samples_df) - 1))
    row = samples_df.iloc[[idx]]
    res = score_dataframe(row)

    summary = (
        f"### {res['decision']}\n"
        f"**Recommended Action:** {res['action']}\n\n"
        f"- **Hybrid Risk Score:** `{res['hybrid_score']:.4f}` "
        f"(Review ≥ `{REVIEW_THRESH:.2f}`, Decline ≥ `{DECLINE_THRESH:.2f}`)\n"
        f"- **XGBoost Probability (90%):** `{res['xgb_prob']:.4f}`\n"
        f"- **Isolation Forest Anomaly (10%):** `{res['iso_score']:.4f}`\n"
    )
    key_cols = [c for c in ["TransactionAmt", "card1_freq", "C13", "C1", "C14", "card6", "D1", "V258"] if c in row.columns]
    preview = row[key_cols].T.reset_index()
    preview.columns = ["Feature", "Value"]
    return summary, preview


def predict_manual(tx_amt, card1_freq, c13, c1, c14, d1, v258):
    base = {col: TRAIN_MEDIANS.get(col, 0.0) for col in FEATURE_COLS}
    updates = {
        "TransactionAmt": tx_amt,
        "card1_freq": card1_freq,
        "C13": c13,
        "C1": c1,
        "C14": c14,
        "D1": d1,
        "V258": v258,
    }
    for k, v in updates.items():
        if k in base:
            base[k] = v

    row = pd.DataFrame([base])
    res = score_dataframe(row)

    return (
        f"### {res['decision']}\n"
        f"**Recommended Action:** {res['action']}\n\n"
        f"- **Hybrid Risk Score:** `{res['hybrid_score']:.4f}` "
        f"(Review ≥ `{REVIEW_THRESH:.2f}`, Decline ≥ `{DECLINE_THRESH:.2f}`)\n"
        f"- **XGBoost Probability (90%):** `{res['xgb_prob']:.4f}`\n"
        f"- **Isolation Forest Anomaly (10%):** `{res['iso_score']:.4f}`\n"
    )


with gr.Blocks(title="Credit Card Fraud Detection — 3-Tier Triage") as demo:
    gr.Markdown(
        "# Credit Card Fraud & Anomaly Detection\n"
        "Hybrid **XGBoost + Isolation Forest** scoring trained on IEEE-CIS (~590k transactions) "
        "with a **3-tier business triage** band (`Approve` / `Review` / `Decline`)."
    )

    with gr.Tab("Sample Test Transactions"):
        gr.Markdown(
            "Select a transaction from the stratified held-out test set:\n"
            "- **Rows 0–9:** Low Risk (`Approve`)\n"
            "- **Rows 10–19:** Medium Risk (`Review / Step-Up OTP`)\n"
            "- **Rows 20–29:** High Risk (`Decline`)"
        )
        row_slider = gr.Slider(0, len(samples_df) - 1, value=0, step=1, label="Sample Row Index")
        run_sample_btn = gr.Button("Score Transaction", variant="primary")
        sample_out = gr.Markdown()
        sample_table = gr.Dataframe(headers=["Feature", "Value"], interactive=False)
        run_sample_btn.click(predict_sample, inputs=row_slider, outputs=[sample_out, sample_table])


    with gr.Tab("Manual Feature Simulator"):
        gr.Markdown("Adjust top SHAP features to see how risk scores and triage decisions respond (remaining features use training medians).")
        with gr.Row():
            tx_amt = gr.Number(value=float(TRAIN_MEDIANS.get("TransactionAmt", 68.0)), label="TransactionAmt")
            card1_freq = gr.Number(value=float(TRAIN_MEDIANS.get("card1_freq", 100.0)), label="card1_freq")
            c13 = gr.Number(value=float(TRAIN_MEDIANS.get("C13", 3.0)), label="C13")
            c1 = gr.Number(value=float(TRAIN_MEDIANS.get("C1", 1.0)), label="C1")
        with gr.Row():
            c14 = gr.Number(value=float(TRAIN_MEDIANS.get("C14", 1.0)), label="C14")
            d1 = gr.Number(value=float(TRAIN_MEDIANS.get("D1", 0.0)), label="D1")
            v258 = gr.Number(value=float(TRAIN_MEDIANS.get("V258", 0.0)), label="V258")
        run_manual_btn = gr.Button("Simulate Risk Score", variant="primary")
        manual_out = gr.Markdown()
        run_manual_btn.click(
            predict_manual,
            inputs=[tx_amt, card1_freq, c13, c1, c14, d1, v258],
            outputs=manual_out
        )

if __name__ == "__main__":
    demo.launch()