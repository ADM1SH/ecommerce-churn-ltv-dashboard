"""Train a churn classifier and an LTV regressor on the RFM features."""
import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import train_test_split

from features import build_features_and_labels

FEATURE_COLS = ["recency_days", "frequency", "monetary", "avg_order_value", "tenure_days"]


def train(transactions_path: str = "data/transactions.csv", models_dir: str = "models") -> pd.DataFrame:
    txns = pd.read_csv(transactions_path, parse_dates=["order_date"])
    cutoff = txns.order_date.max() - pd.Timedelta(days=90)
    feats = build_features_and_labels(txns, cutoff)

    X = feats[FEATURE_COLS]
    y_churn = feats["churned"]
    y_ltv = feats["future_ltv"]

    X_train, X_test, ychurn_train, ychurn_test, yltv_train, yltv_test = train_test_split(
        X, y_churn, y_ltv, test_size=0.2, random_state=42
    )

    churn_model = GradientBoostingClassifier(random_state=42).fit(X_train, ychurn_train)
    ltv_model = GradientBoostingRegressor(random_state=42).fit(X_train, yltv_train)

    auc = roc_auc_score(ychurn_test, churn_model.predict_proba(X_test)[:, 1])
    mae = mean_absolute_error(yltv_test, ltv_model.predict(X_test))
    print(f"Churn model AUC: {auc:.3f}")
    print(f"LTV model MAE:   ${mae:.2f}")

    import os
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(churn_model, f"{models_dir}/churn_model.joblib")
    joblib.dump(ltv_model, f"{models_dir}/ltv_model.joblib")

    return feats


if __name__ == "__main__":
    train()
