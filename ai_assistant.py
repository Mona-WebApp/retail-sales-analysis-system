import os
import time
import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load API key from .env
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError(
        "Gemini API key not found. Please check your .env file."
    )

# Connect to Gemini
client = genai.Client(api_key=API_KEY)

# ---------------------------------------------------------------------------
# Settings (can be changed in the .env file without editing this code)
# ---------------------------------------------------------------------------
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

# Used automatically if the main model keeps timing out or is overloaded
FALLBACK_MODELS = [
    m.strip()
    for m in os.getenv("GEMINI_FALLBACK_MODELS", "gemini-3.7-flash").split(",")
    if m.strip()
]

# Gemini 3 models "think" before answering and the default level (HIGH) can be
# slow. LOW is fast and still good enough for sales questions.
THINKING_LEVEL = os.getenv("GEMINI_THINKING_LEVEL", "LOW").upper()

TIMEOUT_MS = int(os.getenv("GEMINI_TIMEOUT_SECONDS", "120")) * 1000
MAX_RETRIES = 2            # extra attempts per model
# Thinking tokens count towards this limit, so keep it well above the
# length of the visible answer.
MAX_OUTPUT_TOKENS = 2048

RETRYABLE_CODES = {429, 500, 503, 504}


# ---------------------------------------------------------------------------
# Dataset context
# ---------------------------------------------------------------------------
def _find_col(df, *names):
    """Find a column ignoring case, spaces and underscores."""
    lookup = {
        str(c).lower().replace(" ", "").replace("_", ""): c
        for c in df.columns
    }
    for name in names:
        key = name.lower().replace(" ", "").replace("_", "")
        if key in lookup:
            return lookup[key]
    return None


def compute_kpis(df):
    """
    Calculate exact business figures with pandas, so Gemini does not have to
    guess them from a small summary table (it cannot add up thousands of rows).
    """
    lines = [f"Total records: {len(df):,}"]

    qty_col = _find_col(df, "Quantity")
    price_col = _find_col(df, "UnitPrice", "Price")
    rev_col = _find_col(df, "Revenue", "TotalPrice", "Sales")
    inv_col = _find_col(df, "InvoiceNo", "Invoice", "OrderID")
    cust_col = _find_col(df, "CustomerID", "Customer")
    prod_col = _find_col(df, "Description", "Product", "StockCode")
    country_col = _find_col(df, "Country")
    date_col = _find_col(df, "InvoiceDate", "Date", "OrderDate")

    # Revenue per row
    revenue = None
    if rev_col is not None:
        revenue = pd.to_numeric(df[rev_col], errors="coerce")
        lines.append(f"Revenue column used: '{rev_col}'")
    elif qty_col is not None and price_col is not None:
        revenue = (
            pd.to_numeric(df[qty_col], errors="coerce")
            * pd.to_numeric(df[price_col], errors="coerce")
        )
        lines.append(
            f"Revenue = {qty_col} x {price_col} (calculated; negative "
            "quantities such as returns reduce the total)"
        )

    quantity = (
        pd.to_numeric(df[qty_col], errors="coerce")
        if qty_col is not None else None
    )

    if revenue is not None:
        total_revenue = revenue.sum()
        lines.append(f"TOTAL REVENUE: {total_revenue:,.2f}")

    if quantity is not None:
        lines.append(f"TOTAL QUANTITY SOLD: {quantity.sum():,.0f}")

    if inv_col is not None:
        n_invoices = df[inv_col].nunique()
        lines.append(f"Unique invoices/orders: {n_invoices:,}")
        if revenue is not None and n_invoices:
            lines.append(
                f"AVERAGE ORDER VALUE: {revenue.sum() / n_invoices:,.2f}"
            )

    if cust_col is not None:
        lines.append(f"Unique customers: {df[cust_col].nunique():,}")

    if prod_col is not None:
        lines.append(f"Unique products: {df[prod_col].nunique():,}")

    if country_col is not None and revenue is not None:
        top = (
            revenue.groupby(df[country_col]).sum()
            .sort_values(ascending=False).head(5).round(2)
        )
        lines.append(f"Top 5 countries by revenue: {top.to_dict()}")

    if prod_col is not None and quantity is not None:
        top = (
            quantity.groupby(df[prod_col]).sum()
            .sort_values(ascending=False).head(5)
        )
        lines.append(f"Top 5 products by quantity sold: {top.to_dict()}")

    if date_col is not None:
        dates = pd.to_datetime(df[date_col], errors="coerce")
        if dates.notna().any():
            lines.append(
                f"Date range: {dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}"
            )
            if revenue is not None:
                monthly = (
                    revenue.groupby(dates.dt.to_period("M")).sum().round(2)
                )
                monthly.index = monthly.index.astype(str)
                lines.append(f"Monthly revenue: {monthly.to_dict()}")

    return "\n".join(lines)


def get_dataset_context(df):
    """
    Calculate dataset information once and reuse it.
    """

    # Reuse cached information for the same DataFrame
    if "_gemini_context" in df.attrs:
        return df.attrs["_gemini_context"]

    columns = df.columns.tolist()

    # Basic dataset information
    basic_info = f"""
    Total records: {len(df)}
    Total columns: {len(columns)}
    Column names: {columns}
    """

    # Exact, pre-calculated business figures
    try:
        kpis = compute_kpis(df)
    except Exception as e:
        kpis = f"Could not calculate key figures: {e}"

    # Calculate numerical statistics only
    numeric_columns = df.select_dtypes(include="number")

    if not numeric_columns.empty:
        numeric_summary = numeric_columns.describe().round(2).to_string()
    else:
        numeric_summary = "No numerical columns available."

    # Get limited information about categorical columns
    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool"]
    )

    categorical_summary = ""

    for column in categorical_columns.columns[:10]:
        top_values = df[column].value_counts().head(5).to_dict()
        categorical_summary += f"\n{column}: {top_values}"

    # Use only five sample records
    dataset_preview = df.head(5).to_string(index=False)

    context = f"""
    DATASET INFORMATION:
    {basic_info}

    KEY FIGURES (exact, pre-calculated - use these for totals):
    {kpis}

    NUMERICAL STATISTICS:
    {numeric_summary}

    CATEGORICAL INFORMATION:
    {categorical_summary}

    SAMPLE RECORDS:
    {dataset_preview}
    """

    # Save context for reuse
    df.attrs["_gemini_context"] = context

    return context


# ---------------------------------------------------------------------------
# Gemini call with retries
# ---------------------------------------------------------------------------
def _build_config(use_thinking):
    kwargs = dict(
        max_output_tokens=MAX_OUTPUT_TOKENS,
        temperature=0.2,
        http_options=types.HttpOptions(timeout=TIMEOUT_MS),
    )

    if use_thinking:
        try:
            kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_level=getattr(types.ThinkingLevel, THINKING_LEVEL)
            )
        except Exception:
            # Older google-genai versions do not know thinking_level.
            # Fix with: pip install --upgrade google-genai
            pass

    return types.GenerateContentConfig(**kwargs)


def _is_retryable(error):
    code = getattr(error, "code", None)
    if code in RETRYABLE_CODES:
        return True
    text = str(error).lower()
    return any(
        word in text
        for word in ("deadline", "timed out", "timeout", "unavailable",
                     "overloaded", "resource_exhausted")
    )


def _generate(prompt):
    """Try the main model, retry on timeouts, then try fallback models."""
    last_error = None

    for model in [MODEL_NAME] + FALLBACK_MODELS:
        use_thinking = True

        for attempt in range(MAX_RETRIES + 1):
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=_build_config(use_thinking),
                )

                if response.text:
                    return response.text

                last_error = "The model returned an empty answer."

            except Exception as e:
                last_error = e

                # Model rejected the thinking setting: retry without it
                message = str(e).lower()
                if (
                    use_thinking
                    and getattr(e, "code", None) == 400
                    and "think" in message
                ):
                    use_thinking = False
                    continue

                if not _is_retryable(e):
                    break  # try the next model

            if attempt < MAX_RETRIES:
                time.sleep(2 ** (attempt + 1))  # wait 2 s, then 4 s

    raise RuntimeError(last_error)


def answer_question(df, question, chat_history=None):

    """
    Answer questions using the uploaded retail sales dataset.
    Errors are returned as text that starts with the warning sign.
    """

    if df is None or df.empty:
        return "Please upload a dataset first."

    if not question or not question.strip():
        return "Please enter a question."

    try:

        # Reuse previously calculated dataset information
        dataset_context = get_dataset_context(df)

        # Include only recent conversation history
        history_text = ""

        if chat_history:
            recent = chat_history[-6:]

            # The current question may already be the last entry
            if (
                recent
                and recent[-1].get("role") == "user"
                and recent[-1].get("content") == question
            ):
                recent = recent[:-1]

            history_text = "\n".join(
                f"{m['role'].capitalize()}: {m['content']}"
                for m in recent[-4:]
                if not str(m["content"]).startswith("\u26a0\ufe0f")
            )

        prompt = f"""
        You are an intelligent Retail Sales Analysis Assistant.

        Answer questions using the provided retail sales dataset.

        Instructions:
        - Use simple English.
        - Give clear and useful business insights.
        - Use the exact KEY FIGURES for totals, averages and rankings.
        - Never invent numerical results.
        - If information is unavailable, say so.
        - Keep answers clear and concise.
        - Use the conversation history when relevant.

        {dataset_context}

        Previous conversation:
        {history_text}

        User question:
        {question}
        """

        return _generate(prompt)

    except Exception as e:
        return (
            "\u26a0\ufe0f The AI service could not answer right now. "
            "Please try again in a moment.\n\n"
            f"Technical details: {e}"
        )