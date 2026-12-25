"""
FraudLens-AI
Batch Transaction Analysis
"""

import csv
import hashlib
import io
import math

import pandas as pd
import requests
import streamlit as st
import plotly.express as px

from dashboard.config import (
    API_BASE_URL,
    BATCH_API_TIMEOUT,
    FEATURE_NAMES,
    MAX_BATCH_SIZE,
    MAX_UPLOAD_SIZE_BYTES,
    MODEL_SCORE_NOTE,
)

from dashboard.components import (
    render_page_header,
    render_section_header,
    render_kpi_grid,
    render_model_notice,
)

from dashboard.charts import get_chart_config


# ============================================================
# SAMPLE CSV
# ============================================================

def create_sample_csv():

    transactions = []

    for index in range(5):

        transaction = {
            feature: 0.0
            for feature in FEATURE_NAMES
        }

        transaction["Time"] = 3600.0 * (index + 1)
        transaction["Amount"] = 150.0 * (index + 1)

        transaction["transaction_id"] = (
            f"BATCH-DEMO-{index + 1:03d}"
        )

        transactions.append(transaction)

    return pd.DataFrame(transactions).to_csv(
        index=False
    ).encode("utf-8")


# ============================================================
# CSV VALIDATION
# ============================================================

def validate_csv(file_bytes):

    if not file_bytes:
        raise ValueError("The CSV file is empty.")

    if len(file_bytes) > MAX_UPLOAD_SIZE_BYTES:
        raise ValueError("File exceeds the 10 MB limit.")

    try:

        content = file_bytes.decode("utf-8-sig")

        reader = csv.reader(
            io.StringIO(content),
            strict=True,
        )

        headers = next(reader, None)

        if not headers:
            raise ValueError("CSV headers are missing.")

        if len(headers) != len(set(headers)):
            raise ValueError("Duplicate column names found.")

        missing = set(FEATURE_NAMES) - set(headers)

        if missing:
            raise ValueError(
                "Missing columns: "
                + ", ".join(sorted(missing))
            )

        allowed = set(FEATURE_NAMES) | {
            "transaction_id",
            "Class",
        }

        extra = set(headers) - allowed

        if extra:
            raise ValueError(
                "Unexpected columns: "
                + ", ".join(sorted(extra))
            )

        transactions = []

        for row_number, row in enumerate(
            reader,
            start=2,
        ):

            if len(row) != len(headers):
                raise ValueError(
                    f"Invalid column count in row {row_number}."
                )

            if len(transactions) >= MAX_BATCH_SIZE:
                raise ValueError(
                    f"Maximum {MAX_BATCH_SIZE} transactions allowed."
                )

            record = dict(zip(headers, row))

            transaction = {}

            for feature in FEATURE_NAMES:

                try:
                    value = float(record[feature])

                except (ValueError, TypeError):
                    raise ValueError(
                        f"Row {row_number}: "
                        f"{feature} must be numeric."
                    )

                if not math.isfinite(value):
                    raise ValueError(
                        f"Row {row_number}: "
                        f"{feature} contains an invalid value."
                    )

                if feature in ("Time", "Amount") and value < 0:
                    raise ValueError(
                        f"Row {row_number}: "
                        f"{feature} cannot be negative."
                    )

                transaction[feature] = value

            transaction_id = record.get(
                "transaction_id",
                "",
            ).strip()

            if len(transaction_id) > 100:
                raise ValueError(
                    f"Row {row_number}: "
                    "Transaction ID is too long."
                )

            transaction["transaction_id"] = (
                transaction_id
                or f"BATCH-{len(transactions) + 1:04d}"
            )

            # Class is deliberately excluded from inference.
            transactions.append(transaction)

        if not transactions:
            raise ValueError("No transactions found.")

        return transactions

    except UnicodeDecodeError:
        raise ValueError("Please upload a UTF-8 CSV file.")

    except csv.Error as error:
        raise ValueError("Invalid CSV structure.") from error


# ============================================================
# BACKEND PREDICTION
# ============================================================

def predict_batch(transactions):

    response = requests.post(
        f"{API_BASE_URL}/predict/batch",
        json={"transactions": transactions},
        timeout=BATCH_API_TIMEOUT,
    )

    response.raise_for_status()

    result = response.json()

    if len(result["predictions"]) != len(transactions):
        raise ValueError(
            "Backend returned an unexpected prediction count."
        )

    return result


# ============================================================
# RESULTS TABLE
# ============================================================

def create_results_dataframe(transactions, result):

    records = []

    for transaction, prediction in zip(
        transactions,
        result["predictions"],
        strict=True,
    ):

        records.append({
            "Transaction ID": transaction["transaction_id"],
            "Time": transaction["Time"],
            "Amount": transaction["Amount"],
            "Prediction": prediction["prediction_label"],
            "Fraud Score": prediction["fraud_score"],
            "Risk Level": prediction["risk_level"],
            "Processing Time (ms)": prediction[
                "processing_time_ms"
            ],
        })

    return pd.DataFrame(records)


def safe_csv_export(dataframe):

    export = dataframe.copy()

    def sanitize(value):

        if isinstance(value, str):

            if (
                value.lstrip().startswith(
                    ("=", "+", "-", "@")
                )
                or value.startswith(("\t", "\r", "\n"))
            ):
                return "'" + value

        return value

    for column in export.select_dtypes(
        include=["object", "string"]
    ).columns:

        export[column] = export[column].map(sanitize)

    return export.to_csv(
        index=False
    ).encode("utf-8-sig")


# ============================================================
# RESULTS VISUALIZATION
# ============================================================

def render_batch_results(transactions, result):

    dataframe = create_results_dataframe(
        transactions,
        result,
    )

    render_section_header(
        "Batch Prediction Summary",
        "Model predictions for uploaded transactions.",
    )

    render_kpi_grid(
        [
            {
                "label": "Total Transactions",
                "value": f"{result['total_transactions']:,}",
                "color": "primary",
            },
            {
                "label": "Predicted Legitimate",
                "value": f"{result['legitimate_transactions']:,}",
                "color": "success",
            },
            {
                "label": "Flagged as Fraud",
                "value": f"{result['fraudulent_transactions']:,}",
                "color": "danger",
            },
            {
                "label": "Fraud Flag Rate",
                "value": f"{result['fraud_flag_rate']:.2%}",
                "color": "warning",
            },
        ],
        columns=4,
    )

    st.caption(
        "These are model predictions, not confirmed fraud labels."
    )

    left, right = st.columns(2)

    with left:

        distribution = (
            dataframe["Prediction"]
            .value_counts()
            .rename_axis("Prediction")
            .reset_index(name="Transactions")
        )

        figure = px.pie(
            distribution,
            names="Prediction",
            values="Transactions",
            hole=0.65,
            title="Prediction Distribution",
            template="plotly_dark",
            color="Prediction",
            color_discrete_map={
                "Legitimate": "#22C55E",
                "Fraud": "#EF4444",
            },
        )

        figure.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )

        st.plotly_chart(
            figure,
            width="stretch",
            config=get_chart_config(),
            key="batch_distribution",
        )

    with right:

        figure = px.histogram(
            dataframe,
            x="Fraud Score",
            nbins=20,
            title="Fraud Score Distribution",
            template="plotly_dark",
            color_discrete_sequence=["#38BDF8"],
        )

        figure.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            xaxis_range=[0, 1],
        )

        st.plotly_chart(
            figure,
            width="stretch",
            config=get_chart_config(),
            key="batch_scores",
        )

    render_section_header(
        "Transaction Results",
        "Filter, inspect and export model predictions.",
    )

    filter_option = st.selectbox(
        "Filter predictions",
        [
            "All Transactions",
            "Fraud",
            "Legitimate",
        ],
        key="batch_filter",
    )

    filtered = dataframe.copy()

    if filter_option != "All Transactions":

        filtered = filtered[
            filtered["Prediction"] == filter_option
        ]

    filtered = filtered.sort_values(
        "Fraud Score",
        ascending=False,
    )

    st.caption(
        f"Showing {len(filtered):,} "
        f"of {len(dataframe):,} transactions."
    )

    st.dataframe(
        filtered,
        width="stretch",
        hide_index=True,
        column_config={
            "Fraud Score": st.column_config.NumberColumn(
                format="%.8f"
            ),
            "Amount": st.column_config.NumberColumn(
                format="%.2f"
            ),
            "Processing Time (ms)": (
                st.column_config.NumberColumn(
                    format="%.2f"
                )
            ),
        },
    )

    st.download_button(
        "Download All Prediction Results",
        data=safe_csv_export(dataframe),
        file_name="fraudlens_batch_results.csv",
        mime="text/csv",
        width="stretch",
    )

    st.metric(
        "Total Backend Processing Time",
        f"{result['total_processing_time_ms']:.2f} ms",
    )

    st.caption(
        f"Model: {result['model_name']} | "
        f"Version: {result['model_version']}"
    )

    st.caption(MODEL_SCORE_NOTE)


# ============================================================
# MAIN PAGE
# ============================================================

def render_batch_analysis():

    render_page_header(
        "Batch Transaction Analysis",
        "Analyze multiple transactions using machine learning.",
        "📂",
    )

    st.info(
        "Upload a CSV containing raw Time, Amount "
        "and V1–V28 features. "
        "Do not upload card numbers or personal information."
    )

    render_section_header(
        "Upload Transactions",
        "Maximum 1,000 transactions per CSV file.",
    )

    st.download_button(
        "Download Sample CSV",
        data=create_sample_csv(),
        file_name="fraudlens_sample_transactions.csv",
        mime="text/csv",
    )

    st.caption(
        "The sample contains five synthetic transactions. "
        "It does not guarantee fraudulent predictions."
    )

    uploaded_file = st.file_uploader(
        "Choose a transaction CSV",
        type=["csv"],
        key="batch_csv_upload",
    )

    if uploaded_file is None:

        st.session_state.pop("batch_result", None)

        st.info("Upload a CSV file to begin analysis.")

        render_model_notice()

        return

    file_bytes = uploaded_file.getvalue()

    file_hash = hashlib.sha256(
        file_bytes
    ).hexdigest()

    try:

        transactions = validate_csv(file_bytes)

    except ValueError as error:

        st.session_state.pop("batch_result", None)

        st.error(str(error))

        return

    st.success(
        f"CSV validation passed: "
        f"{len(transactions):,} transactions."
    )

    with st.expander("Preview Uploaded Transactions"):

        st.dataframe(
            pd.DataFrame(transactions).head(10),
            width="stretch",
            hide_index=True,
        )

    if st.button(
        "Analyze Transactions",
        type="primary",
        width="stretch",
    ):

        st.session_state.pop("batch_result", None)

        try:

            with st.spinner("Analyzing transactions..."):

                result = predict_batch(transactions)

            st.session_state["batch_result"] = {
                "file_hash": file_hash,
                "result": result,
            }

        except requests.Timeout:

            st.error("Backend request timed out.")

        except requests.ConnectionError:

            st.error(
                "Cannot connect to FastAPI. "
                "Make sure the backend is running."
            )

        except requests.RequestException:

            st.error("Backend prediction request failed.")

        except (ValueError, KeyError, TypeError):

            st.error("Invalid backend response.")

    saved = st.session_state.get("batch_result")

    if saved and saved["file_hash"] == file_hash:

        render_batch_results(
            transactions,
            saved["result"],
        )

    st.divider()

    render_model_notice()


# ============================================================
# TESTING
# ============================================================

def run_batch_tests():

    print("=" * 60)
    print("FRAUDLENS-AI BATCH ANALYSIS TEST")
    print("=" * 60)

    sample = create_sample_csv()

    transactions = validate_csv(sample)

    assert len(transactions) == 5

    assert all(
        feature in transactions[0]
        for feature in FEATURE_NAMES
    )

    print("[PASS] Sample CSV generation")
    print("[PASS] CSV input validation")

    result = predict_batch(transactions)

    assert result["total_transactions"] == 5

    print("[PASS] Backend batch prediction")

    dataframe = create_results_dataframe(
        transactions,
        result,
    )

    assert len(dataframe) == 5

    print("[PASS] Prediction results dataframe")

    exported = safe_csv_export(dataframe)

    assert len(exported) > 0

    print("[PASS] CSV results export")

    print("\n", dataframe.to_string(index=False))

    print("\nBATCH ANALYSIS PAGE: READY")
    print("=" * 60)


if __name__ == "__main__":

    run_batch_tests()