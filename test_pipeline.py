"""Smoke test: tiny synthetic transaction log -> features -> sane labels. Run: python test_pipeline.py"""
import pandas as pd

from features import build_features_and_labels


def demo():
    txns = pd.DataFrame([
        {"customer_id": 1, "order_date": pd.Timestamp("2024-01-01"), "amount": 50.0},
        {"customer_id": 1, "order_date": pd.Timestamp("2024-02-01"), "amount": 60.0},
        {"customer_id": 2, "order_date": pd.Timestamp("2024-01-01"), "amount": 20.0},
    ])
    cutoff = pd.Timestamp("2024-01-15")
    feats = build_features_and_labels(txns, cutoff)

    cust1 = feats[feats.customer_id == 1].iloc[0]
    cust2 = feats[feats.customer_id == 2].iloc[0]

    assert cust1.frequency == 1  # only the Jan 1 order is before cutoff
    assert cust1.churned == 0  # customer 1 came back after cutoff (Feb 1)
    assert cust1.future_ltv == 60.0
    assert cust2.churned == 1  # customer 2 never returns after cutoff
    assert cust2.future_ltv == 0.0
    print("OK: features + churn/LTV labels are consistent")


if __name__ == "__main__":
    demo()
