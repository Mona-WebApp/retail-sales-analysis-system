
import matplotlib.pyplot as plt
import seaborn as sns


def create_visualizations(df):

    sns.set_theme(style="whitegrid")

    # 1. Monthly Revenue
    monthly_sales = df.groupby("Month")["Revenue"].sum().sort_index()

    fig1, ax1 = plt.subplots(figsize=(10, 5))
    monthly_sales.plot(kind="bar", ax=ax1)
    ax1.set_title("Monthly Revenue")
    ax1.set_xlabel("Month")
    ax1.set_ylabel("Revenue")
    fig1.tight_layout()

    # 2. Top 10 Products
    top_products = (
        df.groupby("Description")["Quantity"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
        .sort_values()
    )

    fig2, ax2 = plt.subplots(figsize=(10, 6))
    top_products.plot(kind="barh", ax=ax2)
    ax2.set_title("Top 10 Products")
    ax2.set_xlabel("Quantity Sold")
    ax2.set_ylabel("Product")
    fig2.tight_layout()

    # 3. Top 10 Countries by Revenue
    top_countries = (
        df.groupby("Country")["Revenue"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )

    fig3, ax3 = plt.subplots(figsize=(10, 5))
    top_countries.plot(kind="bar", ax=ax3)
    ax3.set_title("Top 10 Countries by Revenue")
    ax3.set_xlabel("Country")
    ax3.set_ylabel("Revenue")
    fig3.tight_layout()

    # 4. Revenue Distribution
    fig4, ax4 = plt.subplots(figsize=(10, 5))
    sns.histplot(df["Revenue"].dropna(), bins=50, kde=True, ax=ax4)
    ax4.set_title("Revenue Distribution")
    ax4.set_xlabel("Revenue")
    ax4.set_ylabel("Frequency")
    fig4.tight_layout()

    return [fig1, fig2, fig3, fig4]
