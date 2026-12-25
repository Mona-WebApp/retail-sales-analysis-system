
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent.parent

input_file = BASE_DIR / "cleaned_data" / "retail_features.csv"
reports_dir = BASE_DIR / "reports"

reports_dir.mkdir(exist_ok=True)

df = pd.read_csv(input_file)

# Prepare monthly sales
monthly_sales = (
    df.groupby(["Year", "Month"])["Revenue"]
    .sum()
    .reset_index()
)

# Create time feature
monthly_sales["Time"] = range(len(monthly_sales))

X = monthly_sales[["Time"]]
y = monthly_sales["Revenue"]

# Split data chronologically
split = int(len(monthly_sales) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict test data
predictions = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("MODEL EVALUATION RESULTS")
print("=" * 40)

print("\nMean Absolute Error:", round(mae, 2))
print("Mean Squared Error:", round(mse, 2))
print("R2 Score:", round(r2, 4))

# Actual vs Predicted graph
plt.figure(figsize=(10, 5))

plt.plot(y_test.values, label="Actual Sales", marker="o")
plt.plot(predictions, label="Predicted Sales", marker="o")

plt.title("Actual vs Predicted Sales")
plt.xlabel("Test Month")
plt.ylabel("Revenue")
plt.legend()
plt.tight_layout()

plt.savefig(reports_dir / "actual_vs_predicted.png")
plt.show()
plt.close()

print("\nMODEL EVALUATION COMPLETED!")
print("Graph saved in:", reports_dir)
