import time
import streamlit as st
import pandas as pd
import numpy as np
import sys
import importlib
from pathlib import Path

def timed_import(module_name):
    start = time.perf_counter()

    module = importlib.import_module(module_name)

    elapsed = time.perf_counter() - start
    print(f"[STARTUP] {module_name}: {elapsed:.2f} seconds")

    return module

# Add src folder to Python path
BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"

sys.path.insert(0, str(SRC_DIR))

# Import Member 1 modules
inspect_module = timed_import("01_inspect_data")

cleaning_module = timed_import("03_ai_cleaning")

comparison_module = timed_import("12_before_after_comparison")

feature_module = timed_import("04_feature_engineering")

sales_module = timed_import("06_sales_analysis")

visualization_module = timed_import("07_sales_visualization")

st.set_page_config(
    page_title="Retail Sales Analysis System",
    page_icon="🛍️",
    layout="wide"
)

# Sidebar navigation
st.sidebar.title("🛍️ Retail Sales System")
st.sidebar.write("Navigate through the application")

page = st.sidebar.radio(
    "Select a Section",
    [
        "Home",
        "Data Upload",
        "Data Cleaning",
        "Sales Analysis",
        "Visualizations",
        "AI Assistant"
    ]
)

# Home page
if page == "Home":
    st.title("Welcome to Retail Sales Analysis")
    st.write("Analyze retail sales data with AI-assisted tools.")
    st.info("Select a section from the sidebar to get started.")

# Data Upload page
elif page == "Data Upload":
    st.title("📁 Upload Retail Sales Dataset")

    uploaded_file = st.file_uploader(
        "Choose your retail sales CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file, encoding="latin1")

            st.session_state["original_df"] = df

            if "cleaned_df" not in st.session_state:
                st.session_state["cleaned_df"] = None

            st.success("Dataset uploaded successfully!")

            st.subheader("Dataset Information")

            col1, col2 = st.columns(2)

            with col1:
                st.metric("Total Records", df.shape[0])

            with col2:
                st.metric("Total Columns", df.shape[1])

            st.subheader("Dataset Preview")
            st.dataframe(df.head(10), use_container_width=True)

            st.subheader("Column Names")
            st.write(list(df.columns))

            st.subheader("Data Types")
            st.write(df.dtypes.astype(str))

        except Exception as e:
            st.error(f"Error reading the file: {e}")

    else:
        st.info("Please upload a CSV file to get started.")

# Other sections

elif page == "Data Cleaning":

    st.title("🧹 Data Cleaning Dashboard")
    st.write("Inspect, assess, clean and analyze your retail sales dataset.")

    # Check uploaded dataset
    if "original_df" not in st.session_state:
        st.warning("Please upload a dataset from the Data Upload section first.")

    else:
        original_df = st.session_state["original_df"]

        # Dataset Inspection
        st.header("1. Dataset Inspection")

        inspection = inspect_module.inspect_data(original_df)

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Records", inspection["shape"][0])
        col2.metric("Total Columns", inspection["shape"][1])
        col3.metric("Missing Values", inspection["total_missing"])
        col4.metric("Duplicate Rows", inspection["duplicates"])

        with st.expander("View Dataset Preview"):
            st.dataframe(inspection["head"], use_container_width=True)

        with st.expander("View Column Information"):
            st.write(inspection["columns"])
            st.write("Data Types")
            st.write(inspection["data_types"])

        with st.expander("View Missing Values"):
            st.dataframe(inspection["missing_values"])

        # Data Quality Assessment
        # Data Quality Assessment
        st.header("2. Data Quality Assessment")

        required_columns = ["Quantity", "UnitPrice"]

        if all(col in original_df.columns for col in required_columns):

            quality_module = timed_import("02_data_quality")

            quality = quality_module.assess_data_quality(original_df)
            q1, q2, q3, q4 = st.columns(4)

            q1.metric("Missing Values", quality["total_missing"])
            q2.metric("Duplicates", quality["duplicates"])
            q3.metric("Negative Quantity", quality["negative_quantity"])
            q4.metric("Negative Price", quality["negative_price"])

            st.write("Additional Data Quality Checks")

            q5, q6 = st.columns(2)

            q5.metric("Zero Quantity", quality["zero_quantity"])
            q6.metric("Zero Unit Price", quality["zero_price"])

            with st.expander("View Missing Values by Column"):
                st.dataframe(quality["missing_values"])

        else:
            st.warning(
                "Data quality assessment requires Quantity and UnitPrice columns."
            )

        st.divider()

        # AI Data Cleaning
        st.header("3. AI-Assisted Data Cleaning")

        st.write(
            "Remove duplicate records, handle missing descriptions "
            "and convert invoice dates."
        )

        if st.button("Start Data Cleaning", type="primary"):

            try:
                cleaned_df = cleaning_module.clean_data(original_df)

                st.session_state["cleaned_df"] = cleaned_df
                st.session_state["anomaly_df"] = None

                st.success("Data cleaning completed successfully!")

            except Exception as e:
                st.error(f"Cleaning error: {e}")

        # Display cleaned dataset
        cleaned_df = st.session_state.get("cleaned_df")

        if cleaned_df is not None:

            st.subheader("Cleaned Dataset Preview")

            st.dataframe(cleaned_df.head(10), use_container_width=True)

            st.download_button(
                "Download Cleaned Dataset",
                data=cleaned_df.to_csv(index=False).encode("utf-8"),
                file_name="cleaned_retail_data.csv",
                mime="text/csv"
            )

            st.divider()

            # Before and After Comparison
            st.header("4. Before and After Comparison")

            comparison = comparison_module.compare_data(
                original_df, cleaned_df
            )

            c1, c2 = st.columns(2)

            with c1:
                st.subheader("Before Cleaning")
                st.metric("Records", comparison["original_records"])
                st.metric("Missing Values", comparison["original_missing"])
                st.metric("Duplicate Records", comparison["original_duplicates"])

            with c2:
                st.subheader("After Cleaning")
                st.metric("Records", comparison["cleaned_records"])
                st.metric("Missing Values", comparison["cleaned_missing"])
                st.metric("Duplicate Records", comparison["cleaned_duplicates"])

            st.subheader("Cleaning Results")

            r1, r2, r3 = st.columns(3)

            r1.metric("Records Removed", comparison["records_removed"])
            r2.metric("Duplicates Removed", comparison["duplicates_removed"])
            r3.metric(
                "Missing Values Reduced",
                comparison["missing_values_reduced"]
            )

            with st.expander("View Missing Values Comparison"):
                missing_comparison = pd.DataFrame({
                    "Before Cleaning": comparison["missing_before"],
                    "After Cleaning": comparison["missing_after"]
                })

                st.dataframe(missing_comparison)

            st.divider()

            # AI Anomaly Detection
            st.header("5. AI Anomaly Detection")

            st.write(
                "Isolation Forest identifies unusual retail transactions "
                "using Quantity, UnitPrice and Revenue."
            )

            if st.button("Run Anomaly Detection"):

                try:
                    anomaly_module = timed_import("11_anomaly_detection")

                    anomaly_df, anomaly_summary = (
                        anomaly_module.detect_anomalies(cleaned_df)
                    )
                    st.session_state["anomaly_df"] = anomaly_df
                    st.session_state["anomaly_summary"] = anomaly_summary

                    st.success("Anomaly detection completed!")

                except Exception as e:
                    st.error(f"Anomaly detection error: {e}")

            anomaly_df = st.session_state.get("anomaly_df")

            if anomaly_df is not None:

                summary = st.session_state["anomaly_summary"]

                a1, a2, a3 = st.columns(3)

                a1.metric("Total Records", summary["total_records"])
                a2.metric("Normal Records", summary["normal_records"])
                a3.metric("Anomalies Detected", summary["anomalies_detected"])

                st.subheader("Anomaly Detection Results")

                st.dataframe(
                    anomaly_df[anomaly_df["Anomaly_Status"] == "Anomaly"],
                    use_container_width=True
                )

                st.download_button(
                    "Download Anomaly Results",
                    data=anomaly_df.to_csv(index=False).encode("utf-8"),
                    file_name="anomaly_detection_results.csv",
                    mime="text/csv"
                )

        st.divider()

        # Feature Engineering

        st.divider()

        # Feature Engineering
        st.header("6. Feature Engineering")

        st.write(
            "Create Revenue and date-based features "
            "from the cleaned retail dataset."
        )

        if st.button("Generate Features", type="primary"):

            try:
                feature_df = feature_module.create_features(cleaned_df)

                st.session_state["feature_df"] = feature_df

                st.success(
                    "Feature engineering completed successfully!"
                )

            except Exception as e:
                st.error(f"Feature engineering error: {e}")

        feature_df = st.session_state.get("feature_df")

        if feature_df is not None:

            st.subheader("Feature-Engineered Dataset")

            st.dataframe(
                feature_df.head(10),
                use_container_width=True
            )

            st.write("New Features Created:")

            st.write(["Revenue", "Year", "Month", "Day", "Hour"])

            st.download_button(
                "Download Feature-Engineered Dataset",
                data=feature_df.to_csv(index=False).encode("utf-8"),
                file_name="retail_features.csv",
                mime="text/csv"
            )


elif page == "Sales Analysis":

    st.title("📊 Sales Analysis Dashboard")
    st.write("Explore important retail sales statistics and business insights.")

    feature_df = st.session_state.get("feature_df")

    if feature_df is None:
        st.warning(
            "Please open Data Cleaning and click Generate Features first."
        )

    else:
        try:
            results = sales_module.analyze_sales(feature_df)

            st.header("Key Performance Indicators")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Total Revenue",
                f"{results['total_revenue']:,.2f}"
            )

            col2.metric(
                "Quantity Sold",
                f"{results['total_quantity']:,.0f}"
            )

            col3.metric(
                "Total Transactions",
                f"{results['total_transactions']:,}"
            )

            col4.metric(
                "Average Order Value",
                f"{results['average_order_value']:,.2f}"
            )

            st.divider()

            st.header("Top 10 Selling Products")

            products_df = results["top_products"].rename(
                "Quantity Sold"
            ).reset_index()

            st.dataframe(
                products_df,
                use_container_width=True
            )

            st.header("Top 10 Countries by Revenue")

            countries_df = results["top_countries"].rename(
                "Revenue"
            ).reset_index()

            st.dataframe(
                countries_df,
                use_container_width=True
            )

            st.header("Monthly Revenue")

            monthly_df = results["monthly_revenue"].rename(
                "Revenue"
            ).reset_index()

            st.dataframe(
                monthly_df,
                use_container_width=True
            )

        except Exception as e:
            st.error(f"Sales analysis error: {e}")



elif page == "Visualizations":

    import matplotlib.pyplot as plt

    st.title("📈 Sales Visualizations")
    st.write("Explore visual insights from your retail sales dataset.")

    feature_df = st.session_state.get("feature_df")
    st.write("Selected Page:", page)
    st.write("Feature Dataset Available:", feature_df is not None)

    if feature_df is not None:
        st.write("Dataset Shape:", feature_df.shape)
        st.write("Dataset Columns:", feature_df.columns.tolist())

    if feature_df is None:
        st.warning(
            "Please open Data Cleaning and click Generate Features first."
        )

    else:
        try:
            figures = visualization_module.create_visualizations(feature_df)

            st.header("1. Monthly Revenue")
            st.pyplot(figures[0])
            plt.close(figures[0])

            st.header("2. Top 10 Selling Products")
            st.pyplot(figures[1])
            plt.close(figures[1])

            st.header("3. Top 10 Countries by Revenue")
            st.pyplot(figures[2])
            plt.close(figures[2])

            st.header("4. Revenue Distribution")
            st.pyplot(figures[3])
            plt.close(figures[3])

        except Exception as e:
            st.error(f"Visualization error: {e}")


elif page == "AI Assistant":

    import ai_assistant

    st.title("🤖 AI Analytical Assistant")
    st.write("Ask questions about your retail sales dataset.")

    # Get the available dataset
    feature_df = st.session_state.get("feature_df")
    cleaned_df = st.session_state.get("cleaned_df")
    original_df = st.session_state.get("original_df")

    df = (
        feature_df
        if feature_df is not None
        else cleaned_df
        if cleaned_df is not None
        else original_df
    )

    if df is None:
        st.warning("Please upload your dataset first.")

    else:
        st.success("Dataset connected successfully!")

        if "chat_history" not in st.session_state:
            st.session_state.chat_history = []

        # Display previous messages
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.write(message["content"])

        # Chat input
        question = st.chat_input(
            "Ask something about your retail sales..."
        )

        if question:

            # Conversation so far (before this question)
            previous_history = list(st.session_state.chat_history)

            with st.chat_message("user"):
                st.write(question)

            with st.chat_message("assistant"):
                with st.spinner("Analyzing your sales data..."):
                    import time

                    start_time = time.time()

                    answer = ai_assistant.answer_question(
                        df,
                        question,
                        chat_history=previous_history
                    )

                    elapsed_time = time.time() - start_time

                # Show the answer only once
                if answer.startswith("\u26a0\ufe0f"):
                    st.error(answer)
                else:
                    st.write(answer)

                st.caption(f"Response time: {elapsed_time:.2f} seconds")

            # Save only successful answers, so errors do not pollute the history
            if not answer.startswith("\u26a0\ufe0f"):
                st.session_state.chat_history.append({
                    "role": "user",
                    "content": question
                })
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": answer
                })

        if st.button("Clear Chat"):
            st.session_state.chat_history = []
            st.rerun()