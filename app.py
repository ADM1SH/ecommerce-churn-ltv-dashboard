"""Streamlit dashboard: churn risk + LTV insights over the synthetic transaction log."""
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

import adm_theme

from features import build_features_and_labels
from train import FEATURE_COLS

st.set_page_config(page_title="Churn & LTV Dashboard", layout="wide")
adm_theme.apply()
st.title("Real-Time E-Commerce Customer Churn & LTV Dashboard")


@st.cache_data
def load_features():
    txns = pd.read_csv("data/transactions.csv", parse_dates=["order_date"])
    cutoff = txns.order_date.max() - pd.Timedelta(days=90)
    return build_features_and_labels(txns, cutoff)


@st.cache_resource
def load_models():
    return joblib.load("models/churn_model.joblib"), joblib.load("models/ltv_model.joblib")


feats = load_features()
churn_model, ltv_model = load_models()

X = feats[FEATURE_COLS]
feats["churn_risk"] = churn_model.predict_proba(X)[:, 1]
feats["predicted_ltv"] = ltv_model.predict(X)

col1, col2, col3 = st.columns(3)
col1.metric("Customers", f"{len(feats):,}")
col2.metric("Avg churn risk", f"{feats.churn_risk.mean():.1%}")
col3.metric("Avg predicted LTV", f"${feats.predicted_ltv.mean():,.2f}")

st.subheader("Churn risk vs. predicted LTV")
st.plotly_chart(
    adm_theme.plotly_layout(px.scatter(
        feats, x="churn_risk", y="predicted_ltv", color="frequency",
        hover_data=["customer_id", "recency_days", "monetary"],
        labels={"churn_risk": "Churn risk", "predicted_ltv": "Predicted LTV ($)"},
        # One hue, light to dark: a light chart-1 blue, chart-1, then kit navy.
        color_continuous_scale=["#9DB4E8", adm_theme.C["chart"][0], adm_theme.C["blue"]],
    )),
    use_container_width=True,
)

st.subheader("Highest-risk, highest-value customers")
at_risk = feats[feats.churn_risk > 0.5].sort_values("predicted_ltv", ascending=False)
st.dataframe(at_risk[["customer_id", "churn_risk", "predicted_ltv", "recency_days", "frequency", "monetary"]].head(20))

st.subheader("Feature importance (churn model)")
importance = pd.Series(churn_model.feature_importances_, index=FEATURE_COLS).sort_values()
st.plotly_chart(adm_theme.plotly_layout(px.bar(importance, orientation="h", labels={"value": "Importance", "index": "Feature"},
                                               color_discrete_sequence=adm_theme.C["chart"])))
