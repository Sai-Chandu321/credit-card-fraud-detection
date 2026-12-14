"""Demo. Run: streamlit run app.py (after fraud_detection.py has created model.joblib)."""
import joblib
import pandas as pd
import streamlit as st

bundle = joblib.load("model.joblib")
st.title("Credit Card Fraud Detector")
st.caption(f"Model: {bundle['name']}")
file = st.file_uploader("Upload transactions (CSV with V1-V28 and Amount)", type="csv")
if file:
    data = pd.read_csv(file)
    missing = [c for c in bundle["features"] if c not in data.columns]
    if missing:
        st.error(f"Missing columns: {', '.join(missing)}")
    else:
        data["risk_score"] = bundle["model"].predict_proba(data[bundle["features"]])[:, 1]
        flagged = data[data.risk_score >= bundle["threshold"]]
        st.metric("Flagged transactions", f"{len(flagged)} of {len(data)}")
        st.dataframe(flagged.sort_values("risk_score", ascending=False))
