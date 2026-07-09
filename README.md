# Real-Time E-Commerce Customer Churn & LTV Dashboard

Predicts customer churn and Lifetime Value (LTV) from transaction logs and
presents the results in an interactive Streamlit dashboard.

## How it works
- `generate_data.py` simulates a 2-year transaction log for 2,000 customers
  (swap in a real orders export with the same `customer_id, order_date, amount`
  columns and everything downstream works unchanged).
- `features.py` builds RFM features (recency, frequency, monetary, tenure) from
  a 90-day-before-cutoff window, and derives labels from the 90 days after it —
  `churned` (no repeat purchase) and `future_ltv` (actual future spend).
- `train.py` fits a `GradientBoostingClassifier` (churn) and a
  `GradientBoostingRegressor` (LTV) on the RFM features.
- `app.py` is the Streamlit dashboard: churn-risk-vs-LTV scatter, an at-risk
  customer table, and feature importances.

## Run it
```bash
pip install -r requirements.txt
python generate_data.py   # writes data/transactions.csv
python train.py           # writes models/*.joblib, prints AUC/MAE
streamlit run app.py
python test_pipeline.py   # smoke test for the feature/label logic
```

skipped: XGBoost — sklearn's GradientBoosting gives the same result with one
fewer dependency; swap in `xgboost.XGBClassifier`/`XGBRegressor` if you need
the extra speed on a much larger dataset.
