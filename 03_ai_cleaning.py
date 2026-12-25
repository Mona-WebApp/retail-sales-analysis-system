
import pandas as pd


def clean_data(df):

    # Create a copy to preserve the original dataset
    cleaned_df = df.copy()

    # Remove duplicate records
    cleaned_df = cleaned_df.drop_duplicates()

    # Handle missing Description values
    cleaned_df["Description"] = (
        cleaned_df["Description"].fillna("Unknown")
    )

    # Convert InvoiceDate into datetime format
    cleaned_df["InvoiceDate"] = pd.to_datetime(
        cleaned_df["InvoiceDate"],
        errors="coerce"
    )

    return cleaned_df
