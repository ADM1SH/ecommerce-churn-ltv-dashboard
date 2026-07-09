"""RFM (Recency/Frequency/Monetary) feature engineering + churn/LTV label construction.

We split each customer's history at `cutoff`: everything before is used to build
features, everything after is used to derive the labels. This avoids leaking the
future into the features.
"""
import pandas as pd


def build_features_and_labels(transactions: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    hist = transactions[transactions.order_date <= cutoff]
    future = transactions[transactions.order_date > cutoff]

    grouped = hist.groupby("customer_id")
    features = grouped.agg(
        recency_days=("order_date", lambda s: (cutoff - s.max()).days),
        frequency=("order_date", "count"),
        monetary=("amount", "sum"),
        avg_order_value=("amount", "mean"),
        tenure_days=("order_date", lambda s: (cutoff - s.min()).days),
    ).reset_index()

    future_spend = future.groupby("customer_id")["amount"].sum().rename("future_ltv")
    features = features.merge(future_spend, on="customer_id", how="left")
    features["future_ltv"] = features["future_ltv"].fillna(0.0)
    features["churned"] = (features["future_ltv"] == 0.0).astype(int)

    return features


if __name__ == "__main__":
    txns = pd.read_csv("data/transactions.csv", parse_dates=["order_date"])
    cutoff = txns.order_date.max() - pd.Timedelta(days=90)
    feats = build_features_and_labels(txns, cutoff)
    print(feats.describe())
    print(f"\nChurn rate: {feats.churned.mean():.2%}")
