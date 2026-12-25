import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from xgboost import XGBClassifier

st.set_page_config(
    page_title="Credit Card Fraud Detection — 3-Tier Triage",
    page_icon="🛡️",
    layout="wide",
)

ARTIFACTS_DIR = Path("artifacts")


@st.cache_resource
def load_models_and_meta():
    xgb = XGBClassifier()
    xgb.load_model(ARTIFACTS_DIR / "xgb_model.json")
    iso = joblib.load(ARTIFACTS_DIR / "iso_forest.pkl")
    scaler = joblib.load(ARTIFACTS_DIR / "scaler.pkl")
    with open(ARTIFACTS_DIR / "metadata.json", "r") as f:
        meta = json.load(f)
    return xgb, iso, scaler, meta


@st.cache_data
def load_samples():
    return pd.read_csv(ARTIFACTS_DIR / "sample_transactions.csv")


xgb_model, iso_model, scaler, meta = load_models_and_meta()
samples_df = load_samples()

FEATURE_COLS = meta["feature_cols"]
TRAIN_MEDIANS = meta["train_medians"]
REVIEW_THRESH = float(meta["review_thresh"])
DECLINE_THRESH = float(meta["decline_thresh"])
XGB_WEIGHT = float(meta["xgb_weight"])
ISO_WEIGHT = float(meta["iso_weight"])

TOP_DISPLAY_FEATURES = [
    "TransactionAmt",
    "card1_freq",
    "C13",
    "C1",
    "C14",
    "D1",
    "V258",
    "V70",
    "card6",
]


def score_row(row_df: pd.DataFrame) -> dict:
    X = row_df[FEATURE_COLS].fillna(TRAIN_MEDIANS)
    xgb_prob = float(xgb_model.predict_proba(X)[:, 1][0])
    iso_raw = float(iso_model.decision_function(scaler.transform(X))[0])
    iso_score = float(np.clip((-iso_raw + 0.25) / 0.50, 0.0, 1.0))
    hybrid_score = XGB_WEIGHT * xgb_prob + ISO_WEIGHT * iso_score

    if hybrid_score >= DECLINE_THRESH:
        decision = "DECLINE (High Risk)"
        action = "Hard block transaction and trigger fraud alert."
        level = "error"
    elif hybrid_score >= REVIEW_THRESH:
        decision = "REVIEW (Medium Risk)"
        action = "Step-up verification (OTP / 3DS authentication)."
        level = "warning"
    else:
        decision = "APPROVE (Low Risk)"
        action = "Frictionless approval."
        level = "success"

    return {
        "decision": decision,
        "action": action,
        "level": level,
        "hybrid_score": hybrid_score,
        "xgb_prob": xgb_prob,
        "iso_score": iso_score,
    }


def render_result(res: dict):
    banner = f"**{res['decision']}** — {res['action']}"
    if res["level"] == "error":
        st.error(banner)
    elif res["level"] == "warning":
        st.warning(banner)
    else:
        st.success(banner)

    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Hybrid Risk Score",
        f"{res['hybrid_score']:.4f}",
        help=f"Review ≥ {REVIEW_THRESH:.2f} | Decline ≥ {DECLINE_THRESH:.2f}",
    )
    c2.metric(f"XGBoost Probability ({int(XGB_WEIGHT * 100)}%)", f"{res['xgb_prob']:.4f}")
    c3.metric(f"Isolation Forest Anomaly ({int(ISO_WEIGHT * 100)}%)", f"{res['iso_score']:.4f}")


# --- UI Header ---
st.title("Credit Card Fraud & Transaction Anomaly Detection")
st.markdown(
    "Hybrid **XGBoost (90%) + Isolation Forest (10%)** scoring trained on **IEEE-CIS (~590k transactions)** "
    "with a **3-tier business triage** engine (`Approve` / `Review via OTP` / `Decline`)."
)

tab1, tab2 = st.tabs(["Sample Test Transactions", "Manual Feature Simulator"])

with tab1:
    tiers = [
        score_row(samples_df.iloc[[i]])["decision"].split()[0]
        for i in range(len(samples_df))
    ]
    tier_filter = st.radio(
        "Filter by Triage Tier",
        ["All", "APPROVE", "REVIEW", "DECLINE"],
        horizontal=True,
    )
    valid_indices = [
        i for i, t in enumerate(tiers) if tier_filter == "All" or t == tier_filter
    ]
    if not valid_indices:
        st.info(f"No sample transactions in the {tier_filter} tier.")
    else:
        row_idx = st.selectbox(
            "Select Sample Transaction",
            valid_indices,
            format_func=lambda i: f"Row {i} — {tiers[i]}",
        )
        row_df = samples_df.iloc[[row_idx]]
        res = score_row(row_df)
        render_result(res)

        st.subheader("Key Feature Values")
        display_cols = [c for c in TOP_DISPLAY_FEATURES if c in row_df.columns]
        feat_table = pd.DataFrame(
            {"Feature": display_cols, "Value": [row_df.iloc[0][c] for c in display_cols]}
        )
        st.dataframe(feat_table, width="stretch", hide_index=True)

with tab2:
    st.markdown(
        "Adjust top SHAP risk drivers below to see how scores and triage tiers respond "
        "(remaining features stay anchored at training medians)."
    )
    col1, col2, col3, col4 = st.columns(4)
    tx_amt = col1.number_input("TransactionAmt", value=float(TRAIN_MEDIANS.get("TransactionAmt", 68.0)))
    card1_freq = col2.number_input("card1_freq", value=float(TRAIN_MEDIANS.get("card1_freq", 100.0)))
    c13 = col3.number_input("C13", value=float(TRAIN_MEDIANS.get("C13", 3.0)))
    c1 = col4.number_input("C1", value=float(TRAIN_MEDIANS.get("C1", 1.0)))

    col5, col6, col7 = st.columns(3)
    c14 = col5.number_input("C14", value=float(TRAIN_MEDIANS.get("C14", 1.0)))
    d1 = col6.number_input("D1", value=float(TRAIN_MEDIANS.get("D1", 0.0)))
    v258 = col7.number_input("V258", value=float(TRAIN_MEDIANS.get("V258", 0.0)))

    if st.button("Simulate Risk Score", type="primary"):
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
        render_result(score_row(pd.DataFrame([base])))