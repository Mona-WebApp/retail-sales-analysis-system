
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.linear_model import LinearRegression

BASE_DIR = Path(__file__).resolve().parent.parent

input_file = BASE_DIR / "cleaned_data" / "retail_features.csv"
reports_dir = BASE_DIR / "reports"

reports_dir.mkdir(exist_ok=True)

df = pd.read_csv(input_file)

# Prepare monthly revenue
monthly_sales = (
    df.groupby(["Year", "Month"])["Revenue"]
    .sum()
    .reset_index()
)

monthly_sales["Time"] = range(len(monthly_sales))

# Train model
X = monthly_sales[["Time"]]
y = monthly_sales["Revenue"]

model = LinearRegression()
model.fit(X, y)

# Forecast next 3 months
future_time = pd.DataFrame({
    "Time": range(len(monthly_sales), len(monthly_sales) + 3)
})

forecast = model.predict(future_time)

print("NEXT 3 MONTHS SALES FORECAST")
print("=" * 40)

for i, value in enumerate(forecast, start=1):
    print(f"Month {i}: {value:.2f}")

# Plot forecast
plt.figure(figsize=(10, 5))

plt.plot(
    monthly_sales["Time"],
    y,
    marker="o",
    label="Historical Revenue"
)

plt.plot(
    future_time["Time"],
    forecast,
    marker="o",
    linestyle="--",
    label="Forecast"
)

plt.title("Retail Sales Forecast")
plt.xlabel("Time (Months)")
plt.ylabel("Revenue")
plt.legend()
plt.tight_layout()

plt.savefig(reports_dir / "sales_forecast.png")
plt.show()
plt.close()

print("\nSALES FORECASTING COMPLETED!")
print("Graph saved in:", reports_dir)
