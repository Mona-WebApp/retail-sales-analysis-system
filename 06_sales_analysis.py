
def analyze_sales(df):

    # 1. Total Revenue
    total_revenue = df["Revenue"].sum()

    # 2. Total Quantity Sold
    total_quantity = df["Quantity"].sum()

    # 3. Total Transactions
    total_transactions = df["InvoiceNo"].nunique()

    # 4. Average Order Value
    order_revenue = df.groupby("InvoiceNo")["Revenue"].sum()
    average_order_value = order_revenue.mean()

    # 5. Top 10 Products
    top_products = (
        df.groupby("Description")["Quantity"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )

    # 6. Top 10 Countries
    top_countries = (
        df.groupby("Country")["Revenue"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )

    # 7. Monthly Revenue
    monthly_revenue = (
        df.groupby("Month")["Revenue"].sum()
        .sort_index()
    )

    results = {
        "total_revenue": total_revenue,
        "total_quantity": total_quantity,
        "total_transactions": total_transactions,
        "average_order_value": average_order_value,
        "top_products": top_products,
        "top_countries": top_countries,
        "monthly_revenue": monthly_revenue
    }

    return results
