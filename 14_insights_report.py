import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

df = pd.read_csv(BASE_DIR / "cleaned_data" / "retail_features.csv")
customers = pd.read_csv(BASE_DIR / "cleaned_data" / "customer_summary.csv")
reports_dir = BASE_DIR / "reports"
reports_dir.mkdir(exist_ok=True)

lines = []
def add(text=""):
    lines.append(text)
    print(text)

# ---- Numbers used in the insights ----
total_revenue = df["Revenue"].sum()
total_orders = df["InvoiceNo"].nunique()
aov = df.groupby("InvoiceNo")["Revenue"].sum().mean()

country_rev = df.groupby("Country")["Revenue"].sum().sort_values(ascending=False)
top_country = country_rev.index[0]
top_country_share = country_rev.iloc[0] / total_revenue * 100

product_qty = df.groupby("Description")["Quantity"].sum().sort_values(ascending=False)
product_rev = df.groupby("Description")["Revenue"].sum().sort_values(ascending=False)

monthly = df.groupby(["Year", "Month"])["Revenue"].sum()
best_month = monthly.idxmax()
worst_month = monthly.idxmin()

hour_rev = df.groupby("Hour")["Revenue"].sum()
peak_hour = hour_rev.idxmax()

repeat_pct = (customers["Orders"] > 1).mean() * 100
top10_share = customers["TotalSpent"].nlargest(10).sum() / customers["TotalSpent"].sum() * 100
segments = customers["Segment"].value_counts()

add("KEY FINDINGS AND INSIGHTS")
add("=" * 40)

add("\n1. Overall Performance")
add(f"- Total revenue: {total_revenue:,.2f} from {total_orders:,} orders.")
add(f"- Average order value: {aov:,.2f}.")

add("\n2. Product Performance")
add(f"- Best-selling product by quantity: {product_qty.index[0]} ({product_qty.iloc[0]:,} units).")
add(f"- Highest-revenue product: {product_rev.index[0]} ({product_rev.iloc[0]:,.2f}).")

add("\n3. Country Analysis")
add(f"- {top_country} generates {top_country_share:.1f}% of total revenue.")
add(f"- Runner-up markets: {', '.join(country_rev.index[1:4])}.")

add("\n4. Sales Trends")
add(f"- Highest revenue month: {best_month[1]}/{best_month[0]} ({monthly.max():,.2f}).")
add(f"- Lowest revenue month: {worst_month[1]}/{worst_month[0]} ({monthly.min():,.2f}).")
add(f"- Peak sales hour: {peak_hour}:00.")

add("\n5. Customer Behaviour")
add(f"- Total customers: {len(customers):,}; repeat customers: {repeat_pct:.1f}%.")
add(f"- Top 10 customers contribute {top10_share:.1f}% of customer revenue.")
for seg, n in segments.items():
    add(f"- {seg} segment: {n} customers.")

add("\n6. Recommendations")
add(f"- Focus marketing on {top_country}, but explore the next markets to reduce dependence on one country.")
add("- Keep best-selling products well stocked, especially before the peak month.")
add("- Run loyalty offers for one-time customers to raise the repeat rate.")
add("- Reward High Value customers and re-engage Low Value ones with discounts.")
add(f"- Schedule promotions and staffing around the peak hour ({peak_hour}:00).")

(reports_dir / "insights_report.txt").write_text("\n".join(lines), encoding="utf-8")
print("\nSaved: reports/insights_report.txt")
