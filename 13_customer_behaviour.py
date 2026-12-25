import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

input_file = BASE_DIR / "cleaned_data" / "retail_features.csv"
reports_dir = BASE_DIR / "reports"
reports_dir.mkdir(exist_ok=True)

df = pd.read_csv(input_file)
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

# Customer analysis needs a known CustomerID
df = df.dropna(subset=["CustomerID"])
df["CustomerID"] = df["CustomerID"].astype(int)

sns.set_theme(style="whitegrid")

print("CUSTOMER PURCHASING BEHAVIOUR")
print("=" * 40)

# 1. Customer summary table
customers = df.groupby("CustomerID").agg(
    Orders=("InvoiceNo", "nunique"),
    TotalQuantity=("Quantity", "sum"),
    TotalSpent=("Revenue", "sum"),
    LastPurchase=("InvoiceDate", "max"),
)
customers["AvgOrderValue"] = customers["TotalSpent"] / customers["Orders"]

print("\nTotal Customers:", len(customers))
print("Average Orders per Customer:", round(customers["Orders"].mean(), 2))
print("Average Spend per Customer:", round(customers["TotalSpent"].mean(), 2))

# 2. Top 10 customers by spending
top_customers = customers["TotalSpent"].sort_values(ascending=False).head(10)
print("\nTop 10 Customers by Spending:")
print(top_customers.round(2))

# 3. One-time vs repeat customers
repeat = (customers["Orders"] > 1).sum()
one_time = (customers["Orders"] == 1).sum()
repeat_pct = repeat / len(customers) * 100
print(f"\nRepeat Customers: {repeat} ({repeat_pct:.1f}%)")
print(f"One-time Customers: {one_time} ({100 - repeat_pct:.1f}%)")

# 4. When do customers buy? (hour of day and weekday)
df["Weekday"] = df["InvoiceDate"].dt.day_name()
weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday",
                 "Friday", "Saturday", "Sunday"]
orders_by_weekday = (
    df.groupby("Weekday")["InvoiceNo"].nunique().reindex(weekday_order).dropna()
)
orders_by_hour = df.groupby("Hour")["InvoiceNo"].nunique()
print("\nOrders by Weekday:")
print(orders_by_weekday)
print("\nBusiest Hour:", orders_by_hour.idxmax(), "o'clock")

# 5. Simple RFM segmentation
snapshot = df["InvoiceDate"].max() + pd.Timedelta(days=1)
customers["Recency"] = (snapshot - customers["LastPurchase"]).dt.days
customers["R"] = pd.qcut(customers["Recency"].rank(method="first"), 4,
                         labels=[4, 3, 2, 1]).astype(int)
customers["F"] = pd.qcut(customers["Orders"].rank(method="first"), 4,
                         labels=[1, 2, 3, 4]).astype(int)
customers["M"] = pd.qcut(customers["TotalSpent"].rank(method="first"), 4,
                         labels=[1, 2, 3, 4]).astype(int)
customers["RFM_Score"] = customers["R"] + customers["F"] + customers["M"]
customers["Segment"] = pd.cut(
    customers["RFM_Score"], bins=[0, 5, 8, 12],
    labels=["Low Value", "Medium Value", "High Value"]
)
print("\nCustomer Segments (RFM):")
print(customers["Segment"].value_counts())

# Save customer table
customers.to_csv(BASE_DIR / "cleaned_data" / "customer_summary.csv")

# ---- Charts ----
plt.figure(figsize=(10, 6))
top_customers.sort_values().plot(kind="barh")
plt.title("Top 10 Customers by Spending")
plt.xlabel("Total Spent")
plt.tight_layout()
plt.savefig(reports_dir / "top_customers.png")
plt.close()

plt.figure(figsize=(6, 6))
plt.pie([repeat, one_time], labels=["Repeat", "One-time"],
        autopct="%1.1f%%", startangle=90)
plt.title("Repeat vs One-time Customers")
plt.tight_layout()
plt.savefig(reports_dir / "repeat_vs_onetime.png")
plt.close()

plt.figure(figsize=(10, 5))
orders_by_weekday.plot(kind="bar")
plt.title("Orders by Weekday")
plt.xlabel("Weekday")
plt.ylabel("Number of Orders")
plt.tight_layout()
plt.savefig(reports_dir / "orders_by_weekday.png")
plt.close()

plt.figure(figsize=(10, 5))
customers["Segment"].value_counts().plot(kind="bar")
plt.title("Customer Segments (RFM)")
plt.ylabel("Customers")
plt.tight_layout()
plt.savefig(reports_dir / "customer_segments.png")
plt.close()

print("\nCUSTOMER BEHAVIOUR ANALYSIS COMPLETED!")
print("Charts saved in the reports folder.")
