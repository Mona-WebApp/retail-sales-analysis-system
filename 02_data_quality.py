
import pandas as pd


def assess_data_quality(df):

    results = {
        "total_records": len(df),
        "total_columns": len(df.columns),

        "missing_values": df.isnull().sum(),
        "total_missing": df.isnull().sum().sum(),

        "duplicates": df.duplicated().sum(),

        "negative_quantity": (df["Quantity"] < 0).sum(),
        "zero_quantity": (df["Quantity"] == 0).sum(),

        "negative_price": (df["UnitPrice"] < 0).sum(),
        "zero_price": (df["UnitPrice"] == 0).sum()
    }

    return results
