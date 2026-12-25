
import pandas as pd


def compare_data(original, cleaned):

    # Calculate missing values
    original_missing = original.isnull().sum().sum()
    cleaned_missing = cleaned.isnull().sum().sum()

    # Calculate duplicate records
    original_duplicates = original.duplicated().sum()
    cleaned_duplicates = cleaned.duplicated().sum()

    # Generate comparison results
    results = {

        "original_records": len(original),
        "cleaned_records": len(cleaned),

        "original_columns": len(original.columns),
        "cleaned_columns": len(cleaned.columns),

        "original_missing": original_missing,
        "cleaned_missing": cleaned_missing,

        "original_duplicates": original_duplicates,
        "cleaned_duplicates": cleaned_duplicates,

        "records_removed": len(original) - len(cleaned),

        "duplicates_removed": (
            original_duplicates - cleaned_duplicates
        ),

        "missing_values_reduced": (
            original_missing - cleaned_missing
        ),

        "missing_before": original.isnull().sum(),
        "missing_after": cleaned.isnull().sum()
    }

    return results
