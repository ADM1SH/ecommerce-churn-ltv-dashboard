"""Synthetic e-commerce transaction log generator.

No public dataset ships with this repo, so we simulate one: each customer has a
latent "engagement" level that drives purchase frequency and order value, which
gives the downstream churn/LTV models real signal to learn from.
"""
import numpy as np
import pandas as pd

N_CUSTOMERS = 2000
DAYS_OF_HISTORY = 730
RNG = np.random.default_rng(42)


def generate(n_customers: int = N_CUSTOMERS, days: int = DAYS_OF_HISTORY) -> pd.DataFrame:
    start = pd.Timestamp.today().normalize() - pd.Timedelta(days=days)
    rows = []
    engagement = RNG.beta(2, 5, size=n_customers)  # most customers low-to-mid engagement
    avg_order_value = RNG.gamma(shape=4, scale=15, size=n_customers) + 10

    for cust_id in range(n_customers):
        # expected number of orders over the whole window, scaled by engagement
        n_orders = RNG.poisson(lam=max(engagement[cust_id] * 40, 0.3))
        if n_orders == 0:
            continue
        order_days = RNG.integers(0, days, size=n_orders)
        for d in np.sort(order_days):
            amount = max(RNG.normal(avg_order_value[cust_id], avg_order_value[cust_id] * 0.3), 5)
            rows.append({
                "customer_id": cust_id,
                "order_date": start + pd.Timedelta(days=int(d)),
                "amount": round(float(amount), 2),
            })

    return pd.DataFrame(rows).sort_values(["customer_id", "order_date"]).reset_index(drop=True)


if __name__ == "__main__":
    df = generate()
    df.to_csv("data/transactions.csv", index=False)
    print(f"Wrote {len(df)} transactions for {df.customer_id.nunique()} customers to data/transactions.csv")
