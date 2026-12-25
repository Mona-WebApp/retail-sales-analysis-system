
import pandas as pd


def create_features(df):
    # Create a copy of the cleaned dataset
    df = df.copy()

    # Convert InvoiceDate to datetime
    df["InvoiceDate"] = pd.to_datetime(
        df["InvoiceDate"], errors="coerce"
    )

    # Convert numeric columns
    df["Quantity"] = pd.to_numeric(
        df["Quantity"], errors="coerce"
    )
    df["UnitPrice"] = pd.to_numeric(
        df["UnitPrice"], errors="coerce"
    )

    # Create Revenue column
    df["Revenue"] = df["Quantity"] * df["UnitPrice"]

    # Extract date features
    df["Year"] = df["InvoiceDate"].dt.year
    df["Month"] = df["InvoiceDate"].dt.month
    df["Day"] = df["InvoiceDate"].dt.day
    df["Hour"] = df["InvoiceDate"].dt.hour

    return df
