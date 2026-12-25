
import pandas as pd


def inspect_data(df):

    results = {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "head": df.head(),
        "data_types": df.dtypes.astype(str),
        "missing_values": df.isnull().sum(),
        "total_missing": df.isnull().sum().sum(),
        "duplicates": df.duplicated().sum()
    }

    return results
