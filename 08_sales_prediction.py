

import pandas as pd
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

BASE_DIR = Path(__file__).resolve().parent.parent

input_file = BASE_DIR / "cleaned_data" / "retail_features.csv"

df = pd.read_csv(input_file)

# Prepare monthly sales data
monthly_sales = (
    df.groupby(["Year", "Month"])["Revenue"]
    .sum()
    .reset_index()
)

# Create time feature
monthly_sales["Time"] = range(len(monthly_sales))

# Input and output
X = monthly_sales[["Time"]]
y = monthly_sales["Revenue"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Predict sales
predictions = model.predict(X)

# Evaluate model
mae = mean_absolute_error(y, predictions)
r2 = r2_score(y, predictions)

print("SALES PREDICTION RESULTS")
print("=" * 40)

print("\nActual Monthly Revenue:")
print(y)

print("\nPredicted Monthly Revenue:")
print(predictions.round(2))

print("\nMean Absolute Error:", round(mae, 2))
print("R2 Score:", round(r2, 4))

# Predict next month
next_month = pd.DataFrame({"Time": [len(monthly_sales)]})
future_sales = model.predict(next_month)

print("\nPredicted Next Month Revenue:", round(future_sales[0], 2))

print("\nSALES PREDICTION COMPLETED!")
