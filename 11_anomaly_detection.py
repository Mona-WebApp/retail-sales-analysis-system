
import pandas as pd
from sklearn.ensemble import IsolationForest


def detect_anomalies(df):

    # Create a copy of the dataset
    result_df = df.copy()

    # Select numerical features
    features = ["Quantity", "UnitPrice"]

    # Convert columns to numeric
    for col in features:
        result_df[col] = pd.to_numeric(
            result_df[col], errors="coerce"
        )

    # Create Revenue feature
    result_df["Revenue"] = (
        result_df["Quantity"] * result_df["UnitPrice"]
    )

    # Select model features
    model_features = ["Quantity", "UnitPrice", "Revenue"]

    X = result_df[model_features].copy()

    # Handle missing numerical values
    X = X.fillna(X.median())

    # Apply Isolation Forest
    model = IsolationForest(
        contamination="auto",
        random_state=42
    )

    predictions = model.fit_predict(X)

    # Store anomaly results
    result_df["Anomaly_Status"] = predictions
    result_df["Anomaly_Status"] = (
        result_df["Anomaly_Status"].map({
            1: "Normal",
            -1: "Anomaly"
        })
    )

    # Calculate anomaly scores
    result_df["Anomaly_Score"] = (
        model.decision_function(X)
    )

    # Calculate summary
    summary = {
        "total_records": len(result_df),
        "normal_records": (predictions == 1).sum(),
        "anomalies_detected": (predictions == -1).sum()
    }

    return result_df, summary
