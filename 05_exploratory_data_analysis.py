
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

input_file = BASE_DIR / "cleaned_data" / "retail_features.csv"
reports_dir = BASE_DIR / "reports"

reports_dir.mkdir(exist_ok=True)

# Load cleaned working dataset
df = pd.read_csv(input_file)

print("EXPLORATORY DATA ANALYSIS")

# 1. Dataset information
print("\nDataset Shape:")
print(df.shape)

# 2. Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# 3. Top 10 selling products
top_products = (
    df.groupby("Description")["Quantity"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

print("\nTop 10 Products:")
print(top_products)

# 4. Monthly revenue
monthly_sales = df.groupby("Month")["Revenue"].sum()

print("\nMonthly Revenue:")
print(monthly_sales)

# 5. Revenue by country
country_sales = (
    df.groupby("Country")["Revenue"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

print("\nTop 10 Countries:")
print(country_sales)

# 6. Monthly revenue chart
plt.figure(figsize=(10, 5))
monthly_sales.plot(kind="bar")
plt.title("Monthly Revenue")
plt.xlabel("Month")
plt.ylabel("Revenue")
plt.tight_layout()
plt.savefig(reports_dir / "monthly_revenue.png")
plt.close()

# 7. Top 10 countries chart
plt.figure(figsize=(10, 5))
country_sales.plot(kind="bar")
plt.title("Top 10 Countries by Revenue")
plt.xlabel("Country")
plt.ylabel("Revenue")
plt.tight_layout()
plt.savefig(reports_dir / "top_countries_revenue.png")
plt.close()

# 8. Revenue distribution
plt.figure(figsize=(10, 5))
sns.histplot(df["Revenue"], bins=30, kde=True)
plt.title("Revenue Distribution")
plt.xlabel("Revenue")
plt.tight_layout()
plt.savefig(reports_dir / "revenue_distribution.png")
plt.close()

# 9. Quantity boxplot
plt.figure(figsize=(10, 5))
sns.boxplot(x=df["Quantity"])
plt.title("Quantity Outlier Detection")
plt.tight_layout()
plt.savefig(reports_dir / "quantity_boxplot.png")
plt.close()

print("\nEDA COMPLETED!")


