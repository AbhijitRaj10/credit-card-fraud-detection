import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from xgboost import XGBClassifier

st.set_page_config(
    page_title="Credit Card Fraud Detection — Ops Triage Console",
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


def score_batch(df: pd.DataFrame) -> pd.DataFrame:
    X = df[FEATURE_COLS].fillna(TRAIN_MEDIANS)
    xgb_probs = xgb_model.predict_proba(X)[:, 1]
    iso_raw = -iso_model.decision_function(scaler.transform(X))
    iso_scores = np.clip((iso_raw + 0.25) / 0.50, 0.0, 1.0)
    hybrid_scores = XGB_WEIGHT * xgb_probs + ISO_WEIGHT * iso_scores

    decisions = np.where(
        hybrid_scores >= DECLINE_THRESH,
        "DECLINE",
        np.where(hybrid_scores >= REVIEW_THRESH, "REVIEW", "APPROVE"),
    )

    amt_vals = (
        df["TransactionAmt"].round(2).values
        if "TransactionAmt" in df.columns
        else np.zeros(len(df))
    )

    return pd.DataFrame(
        {
            "Tx_ID": [f"TX-{i + 1:03d}" for i in range(len(df))],
            "Amount": amt_vals,
            "Hybrid_Risk": np.round(hybrid_scores, 4),
            "XGBoost_Prob": np.round(xgb_probs, 4),
            "IsoForest_Anomaly": np.round(iso_scores, 4),
            "Decision": decisions,
            "_row_idx": np.arange(len(df)),
        }
    )


def render_case_verdict(
    decision: str,
    hybrid: float,
    xgb_p: float,
    iso_s: float,
    deltas: tuple[float, float, float] | None = None,
):
    if decision == "DECLINE":
        st.error("**DECLINE (High Risk)** — Hard block transaction and trigger fraud alert.")
    elif decision == "REVIEW":
        st.warning("**REVIEW (Medium Risk)** — Step-up verification (OTP / 3DS authentication).")
    else:
        st.success("**APPROVE (Low Risk)** — Frictionless approval.")

    c1, c2, c3 = st.columns(3)
    if deltas is not None:
        d_hyb, d_xgb, d_iso = deltas
        c1.metric(
            "Hybrid Risk Score",
            f"{hybrid:.4f}",
            delta=f"{d_hyb:+.4f}",
            delta_color="inverse",
            help=f"Review ≥ {REVIEW_THRESH:.2f} | Decline ≥ {DECLINE_THRESH:.2f}",
        )
        c2.metric(
            f"XGBoost Probability ({int(XGB_WEIGHT * 100)}%)",
            f"{xgb_p:.4f}",
            delta=f"{d_xgb:+.4f}",
            delta_color="inverse",
        )
        c3.metric(
            f"Isolation Forest Anomaly ({int(ISO_WEIGHT * 100)}%)",
            f"{iso_s:.4f}",
            delta=f"{d_iso:+.4f}",
            delta_color="inverse",
        )
    else:
        c1.metric(
            "Hybrid Risk Score",
            f"{hybrid:.4f}",
            help=f"Review ≥ {REVIEW_THRESH:.2f} | Decline ≥ {DECLINE_THRESH:.2f}",
        )
        c2.metric(f"XGBoost Probability ({int(XGB_WEIGHT * 100)}%)", f"{xgb_p:.4f}")
        c3.metric(f"Isolation Forest Anomaly ({int(ISO_WEIGHT * 100)}%)", f"{iso_s:.4f}")


def safe_val(row: pd.Series, col: str, fallback: float) -> float:
    val = row.get(col, np.nan)
    if pd.isna(val):
        return float(TRAIN_MEDIANS.get(col, fallback))
    return float(val)


# --- Header ---
st.title("Credit Card Fraud Detection — Ops Triage Console")
st.markdown(
    "Live **XGBoost (90%) + Isolation Forest (10%)** scoring engine trained on **590k+ IEEE-CIS transactions** "
    "with a **3-tier decision policy** (`Approve` / `Review via OTP` / `Decline`)."
)

scored_df = score_batch(samples_df).sort_values("Hybrid_Risk", ascending=False).reset_index(drop=True)

tab1, tab2 = st.tabs(["Fraud-Ops Triage Queue", "Counterfactual Stress-Tester"])

with tab1:
    total_n = len(scored_df)
    n_approve = int((scored_df["Decision"] == "APPROVE").sum())
    n_review = int((scored_df["Decision"] == "REVIEW").sum())
    n_decline = int((scored_df["Decision"] == "DECLINE").sum())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Held-Out Batch Scored", f"{total_n} txns")
    k2.metric("Approved (Frictionless)", f"{n_approve} ({n_approve / total_n:.0%})")
    k3.metric("Review Queue (OTP / 3DS)", f"{n_review} ({n_review / total_n:.0%})")
    k4.metric("Hard Declined (Blocked)", f"{n_decline} ({n_decline / total_n:.0%})")

    st.subheader("Live Scored Transaction Queue")
    st.caption("Ranked highest-to-lowest risk, mirroring a real-time fraud desk prioritization queue.")

    display_queue = scored_df.drop(columns=["_row_idx"])
    st.dataframe(
        display_queue,
        width="stretch",
        hide_index=True,
        column_config={
            "Tx_ID": st.column_config.TextColumn("Transaction ID"),
            "Amount": st.column_config.NumberColumn("Amount ($)", format="$%.2f"),
            "Hybrid_Risk": st.column_config.ProgressColumn(
                "Hybrid Risk",
                min_value=0.0,
                max_value=1.0,
                format="%.4f",
            ),
            "XGBoost_Prob": st.column_config.NumberColumn("XGBoost (90%)", format="%.4f"),
            "IsoForest_Anomaly": st.column_config.NumberColumn("IsoForest (10%)", format="%.4f"),
            "Decision": st.column_config.TextColumn("Triage Action"),
        },
    )

    st.divider()
    st.subheader("Case Deep-Dive Inspector")

    selected_tx = st.selectbox(
        "Select a Transaction ID from the queue to inspect its risk breakdown & key drivers",
        scored_df["Tx_ID"].tolist(),
        format_func=lambda tx: f"{tx}  |  ${scored_df.loc[scored_df['Tx_ID'] == tx, 'Amount'].values[0]:.2f}",
    )

    case = scored_df.loc[scored_df["Tx_ID"] == selected_tx].iloc[0]
    render_case_verdict(
        case["Decision"],
        float(case["Hybrid_Risk"]),
        float(case["XGBoost_Prob"]),
        float(case["IsoForest_Anomaly"]),
    )

    raw_row = samples_df.iloc[int(case["_row_idx"])]
    display_cols = [c for c in TOP_DISPLAY_FEATURES if c in samples_df.columns]
    feat_table = pd.DataFrame(
        {"Feature": display_cols, "Observed Value": [raw_row[c] for c in display_cols]}
    )
    st.dataframe(feat_table, width="stretch", hide_index=True)

with tab2:
    st.markdown(
        "Pick any real transaction from the held-out queue and perturb its top SHAP risk drivers "
        "to see how the live hybrid score and triage decision shift."
    )

    review_rows = scored_df.index[scored_df["Decision"] == "REVIEW"].tolist()
    default_idx = review_rows[0] if review_rows else 0

    base_tx = st.selectbox(
        "Baseline Transaction",
        scored_df["Tx_ID"].tolist(),
        index=default_idx,
        format_func=lambda tx: (
            f"{tx}  |  ${scored_df.loc[scored_df['Tx_ID'] == tx, 'Amount'].values[0]:.2f}  "
            f"(Baseline: {scored_df.loc[scored_df['Tx_ID'] == tx, 'Decision'].values[0]} · "
            f"{scored_df.loc[scored_df['Tx_ID'] == tx, 'Hybrid_Risk'].values[0]:.4f})"
        ),
    )

    base_case = scored_df.loc[scored_df["Tx_ID"] == base_tx].iloc[0]
    orig_row = samples_df.iloc[int(base_case["_row_idx"])].copy()

    col1, col2, col3, col4 = st.columns(4)
    tx_amt = col1.number_input("TransactionAmt ($)", value=safe_val(orig_row, "TransactionAmt", 68.0), key=f"{base_tx}_amt")
    card1_freq = col2.number_input("card1_freq", value=safe_val(orig_row, "card1_freq", 100.0), key=f"{base_tx}_c1f")
    c13 = col3.number_input("C13", value=safe_val(orig_row, "C13", 3.0), key=f"{base_tx}_c13")
    c1 = col4.number_input("C1", value=safe_val(orig_row, "C1", 1.0), key=f"{base_tx}_c1")

    col5, col6, col7 = st.columns(3)
    c14 = col5.number_input("C14", value=safe_val(orig_row, "C14", 1.0), key=f"{base_tx}_c14")
    d1 = col6.number_input("D1", value=safe_val(orig_row, "D1", 0.0), key=f"{base_tx}_d1")
    v258 = col7.number_input("V258", value=safe_val(orig_row, "V258", 0.0), key=f"{base_tx}_v258")

    sim_row = orig_row.copy()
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
        if k in sim_row.index:
            sim_row[k] = v

    sim = score_batch(pd.DataFrame([sim_row])).iloc[0]

    if sim["Decision"] != base_case["Decision"]:
        st.info(f"**Triage Tier Shifted:** `{base_case['Decision']}` → `{sim['Decision']}`")

    deltas = (
        float(sim["Hybrid_Risk"]) - float(base_case["Hybrid_Risk"]),
        float(sim["XGBoost_Prob"]) - float(base_case["XGBoost_Prob"]),
        float(sim["IsoForest_Anomaly"]) - float(base_case["IsoForest_Anomaly"]),
    )
    render_case_verdict(
        sim["Decision"],
        float(sim["Hybrid_Risk"]),
        float(sim["XGBoost_Prob"]),
        float(sim["IsoForest_Anomaly"]),
        deltas=deltas,
    )