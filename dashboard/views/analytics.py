
"""
FraudLens-AI
Financial Analytics Dashboard

Historical fraud amount analysis using
the locked model's held-out test results.
"""

import math

import requests
import streamlit as st

from dashboard.config import (
    API_BASE_URL,
    API_TIMEOUT,
    API_ENDPOINTS,
    HISTORICAL_ANALYTICS_NOTE,
    MODEL_SCORE_NOTE,
)

from dashboard.components import (
    render_page_header,
    render_section_header,
    render_kpi_grid,
    render_model_notice,
)

from dashboard.charts import (
    create_financial_impact_chart,
    create_fraud_detection_chart,
    get_chart_config,
)


# ============================================================
# FETCH FINANCIAL ANALYTICS
# ============================================================

def fetch_financial_analytics():

    url = (
        API_BASE_URL
        + API_ENDPOINTS["analytics_summary"]
    )

    response = requests.get(
        url,
        timeout=API_TIMEOUT,
    )

    response.raise_for_status()

    summary = response.json()

    validate_financial_analytics(summary)

    return summary


# ============================================================
# VALIDATE ANALYTICS
# ============================================================

def validate_financial_analytics(summary):

    required_fields = [
        "model_name",
        "model_version",
        "total_test_transactions",
        "actual_fraud_transactions",
        "detected_fraud_transactions",
        "missed_fraud_transactions",
        "false_alerts",
        "total_fraud_amount",
        "detected_fraud_amount",
        "missed_fraud_amount",
        "false_alert_amount",
        "fraud_amount_detection_rate",
        "recall",
        "precision",
        "decision_threshold",
    ]

    if not isinstance(summary, dict):

        raise ValueError(
            "Invalid analytics response."
        )

    missing = [
        field
        for field in required_fields
        if field not in summary
    ]

    if missing:

        raise ValueError(
            f"Missing analytics fields: {missing}"
        )

    numeric_fields = required_fields[2:]

    for field in numeric_fields:

        value = summary[field]

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):

            raise ValueError(
                f"Invalid analytics value: {field}"
            )

    total_amount = summary["total_fraud_amount"]

    detected_amount = summary[
        "detected_fraud_amount"
    ]

    missed_amount = summary[
        "missed_fraud_amount"
    ]

    if not math.isclose(
        detected_amount + missed_amount,
        total_amount,
        rel_tol=1e-9,
        abs_tol=0.01,
    ):

        raise ValueError(
            "Fraud amount totals are inconsistent."
        )

    if (
        summary["detected_fraud_transactions"]
        + summary["missed_fraud_transactions"]
        != summary["actual_fraud_transactions"]
    ):

        raise ValueError(
            "Fraud transaction counts are inconsistent."
        )

    rate = summary[
        "fraud_amount_detection_rate"
    ]

    if not 0 <= rate <= 1:

        raise ValueError(
            "Invalid fraud amount detection rate."
        )

    expected_rate = (
        detected_amount / total_amount
        if total_amount > 0
        else 0.0
    )

    if not math.isclose(
        rate,
        expected_rate,
        rel_tol=1e-6,
        abs_tol=0.0001,
    ):

        raise ValueError(
            "Fraud amount detection rate is inconsistent."
        )

    for field in [
        "recall",
        "precision",
        "decision_threshold",
    ]:

        if not 0 <= summary[field] <= 1:

            raise ValueError(
                f"Invalid metric: {field}"
            )

    return True


# ============================================================
# FINANCIAL KPI CARDS
# ============================================================

def render_financial_kpis(summary):

    render_section_header(
        "Financial Impact Summary",
        "Fraud-related amounts from the "
        "historical held-out test dataset.",
    )

    metrics = [
        {
            "label": "Total Fraud Amount",
            "value": (
                f"{summary['total_fraud_amount']:,.2f}"
            ),
            "description": "Actual fraudulent amount",
            "color": "primary",
        },
        {
            "label": "Detected Fraud Amount",
            "value": (
                f"{summary['detected_fraud_amount']:,.2f}"
            ),
            "description": "Correctly flagged fraud amount",
            "color": "success",
        },
        {
            "label": "Missed Fraud Amount",
            "value": (
                f"{summary['missed_fraud_amount']:,.2f}"
            ),
            "description": "Fraud amount not flagged",
            "color": "danger",
        },
        {
            "label": "False Alert Amount",
            "value": (
                f"{summary['false_alert_amount']:,.2f}"
            ),
            "description": "Legitimate amount flagged",
            "color": "warning",
        },
    ]

    render_kpi_grid(
        metrics,
        columns=4,
    )

    st.caption(
        "Amounts are expressed in the original "
        "dataset units. Detected fraud amount does "
        "not represent actual recovered money."
    )


# ============================================================
# AMOUNT DETECTION RATE
# ============================================================

def render_amount_detection(summary):

    render_section_header(
        "Fraud Amount Detection",
        "Percentage of actual fraudulent transaction "
        "amount correctly flagged by the model.",
    )

    total_amount = summary[
        "total_fraud_amount"
    ]

    detected_rate = summary[
        "fraud_amount_detection_rate"
    ] * 100

    missed_rate = (
        summary["missed_fraud_amount"]
        / total_amount * 100
        if total_amount > 0
        else 0.0
    )

    render_kpi_grid(
        [
            {
                "label": "Amount Detection Rate",
                "value": f"{detected_rate:.2f}%",
                "description": "Detected fraud amount",
                "color": "success",
            },
            {
                "label": "Missed Amount Rate",
                "value": f"{missed_rate:.2f}%",
                "description": "Undetected fraud amount",
                "color": "danger",
            },
            {
                "label": "Transaction Recall",
                "value": (
                    f"{summary['recall'] * 100:.2f}%"
                ),
                "description": "Detected fraud transactions",
                "color": "primary",
            },
        ],
        columns=3,
    )

    st.progress(
        detected_rate / 100,
        text=(
            f"Fraud amount detected: "
            f"{detected_rate:.2f}%"
        ),
    )

    st.info(
        "Transaction recall measures the proportion "
        "of fraudulent transactions detected. "
        "Amount detection measures the proportion "
        "of fraudulent transaction value detected. "
        "These metrics are not interchangeable."
    )


# ============================================================
# INTERACTIVE CHARTS
# ============================================================

def render_financial_charts(summary):

    render_section_header(
        "Financial Impact Visualization",
        "Interactive analysis of detected fraud, "
        "missed fraud and false alerts.",
    )

    financial_chart = (
        create_financial_impact_chart(summary)
    )

    st.plotly_chart(
        financial_chart,
        width="stretch",
        config=get_chart_config(),
        key="financial_impact_chart",
    )

    st.divider()

    render_section_header(
        "Fraud Transaction Detection",
        "Comparison of detected and missed "
        "fraudulent transactions.",
    )

    detection_chart = (
        create_fraud_detection_chart(summary)
    )

    st.plotly_chart(
        detection_chart,
        width="stretch",
        config=get_chart_config(),
        key="financial_detection_chart",
    )


# ============================================================
# TRANSACTION STATISTICS
# ============================================================

def render_transaction_statistics(summary):

    render_section_header(
        "Transaction-Level Analysis",
        "Historical transaction outcomes.",
    )

    render_kpi_grid(
        [
            {
                "label": "Test Transactions",
                "value": (
                    f"{summary['total_test_transactions']:,}"
                ),
                "color": "primary",
            },
            {
                "label": "Actual Fraud Cases",
                "value": (
                    f"{summary['actual_fraud_transactions']:,}"
                ),
                "color": "warning",
            },
            {
                "label": "Detected Fraud Cases",
                "value": (
                    f"{summary['detected_fraud_transactions']:,}"
                ),
                "color": "success",
            },
            {
                "label": "Missed Fraud Cases",
                "value": (
                    f"{summary['missed_fraud_transactions']:,}"
                ),
                "color": "danger",
            },
        ],
        columns=4,
    )

    left, right = st.columns(2)

    with left:

        st.metric(
            "False Alerts",
            f"{summary['false_alerts']:,}",
        )

    with right:

        st.metric(
            "Fraud Prediction Precision",
            f"{summary['precision'] * 100:.2f}%",
        )


# ============================================================
# FINANCIAL INSIGHTS
# ============================================================

def render_financial_insights(summary):

    render_section_header(
        "Financial Risk Insights",
        "Interpretation of historical model results.",
    )

    recall = summary["recall"] * 100

    amount_rate = summary[
        "fraud_amount_detection_rate"
    ] * 100

    difference = recall - amount_rate

    st.success(
        f"The model correctly flagged "
        f"{summary['detected_fraud_transactions']} "
        f"fraudulent transactions representing "
        f"{summary['detected_fraud_amount']:,.2f} "
        f"in transaction amount."
    )

    st.warning(
        f"The model missed "
        f"{summary['missed_fraud_transactions']} "
        f"fraudulent transactions representing "
        f"{summary['missed_fraud_amount']:,.2f} "
        f"in transaction amount."
    )

    st.info(
        f"False alerts affected "
        f"{summary['false_alerts']} legitimate "
        f"transactions representing "
        f"{summary['false_alert_amount']:,.2f} "
        f"in transaction amount."
    )

    if difference > 0.01:

        st.warning(
            f"Amount detection is {difference:.2f} "
            f"percentage points lower than "
            f"transaction recall. Detecting more "
            f"fraud cases does not necessarily mean "
            f"detecting the same proportion of "
            f"fraudulent transaction value."
        )

    elif difference < -0.01:

        st.info(
            f"Amount detection is "
            f"{abs(difference):.2f} percentage "
            f"points higher than transaction recall."
        )

    else:

        st.info(
            "Transaction recall and amount detection "
            "are approximately equal."
        )

    st.caption(
        "False alert amount is not a measured "
        "financial loss. Actual operational costs "
        "and recovered funds are unavailable."
    )


# ============================================================
# MODEL DETAILS
# ============================================================

def render_analytics_model_details(summary):

    with st.expander(
        "View Analytics Model Details"
    ):

        st.write(
            "**Model:**",
            summary["model_name"],
        )

        st.write(
            "**Model version:**",
            summary["model_version"],
        )

        st.write(
            "**Decision threshold:**",
            summary["decision_threshold"],
        )

        st.write(
            "**Evaluation dataset:** Held-out test"
        )

        st.json(summary)


# ============================================================
# MAIN FINANCIAL ANALYTICS PAGE
# ============================================================

def render_analytics():

    render_page_header(
        "Financial Analytics",
        "Analyze the financial impact of "
        "historical fraud detection results.",
        "💰",
    )

    st.info(
        HISTORICAL_ANALYTICS_NOTE
    )

    try:

        with st.spinner(
            "Loading financial analytics..."
        ):

            summary = fetch_financial_analytics()

    except requests.exceptions.Timeout:

        st.error(
            "The analytics request timed out. "
            "Please try again."
        )

        return

    except requests.exceptions.ConnectionError:

        st.error(
            "Cannot connect to the FastAPI backend. "
            "Make sure the backend is running."
        )

        return

    except requests.exceptions.RequestException:

        st.error(
            "Unable to retrieve financial analytics."
        )

        return

    except (ValueError, TypeError):

        st.error(
            "The backend returned invalid "
            "financial analytics."
        )

        return

    render_financial_kpis(summary)

    st.divider()

    render_amount_detection(summary)

    st.divider()

    render_financial_charts(summary)

    st.divider()

    render_transaction_statistics(summary)

    st.divider()

    render_financial_insights(summary)

    render_analytics_model_details(summary)

    st.caption(MODEL_SCORE_NOTE)

    st.divider()

    render_model_notice()


# ============================================================
# MODULE TESTS
# ============================================================

def run_analytics_tests():

    print("=" * 60)

    print(
        "FRAUDLENS-AI FINANCIAL ANALYTICS TESTS"
    )

    print("=" * 60)

    summary = fetch_financial_analytics()

    print(
        "[PASS] Backend analytics connection"
    )

    assert validate_financial_analytics(summary)

    print(
        "[PASS] Financial analytics validation"
    )

    total = summary["total_fraud_amount"]

    detected = summary["detected_fraud_amount"]

    missed = summary["missed_fraud_amount"]

    assert math.isclose(
        detected + missed,
        total,
        abs_tol=0.01,
    )

    print(
        "[PASS] Fraud amount consistency"
    )

    financial_chart = (
        create_financial_impact_chart(summary)
    )

    assert len(financial_chart.data) > 0

    financial_chart.to_json()

    print(
        "[PASS] Financial impact chart"
    )

    detection_chart = (
        create_fraud_detection_chart(summary)
    )

    assert len(detection_chart.data) > 0

    detection_chart.to_json()

    print(
        "[PASS] Fraud detection chart"
    )

    invalid_summary = summary.copy()

    invalid_summary[
        "detected_fraud_amount"
    ] = -1

    try:

        validate_financial_analytics(
            invalid_summary
        )

    except ValueError:

        print(
            "[PASS] Invalid analytics rejection"
        )

    else:

        raise AssertionError(
            "Invalid analytics was accepted."
        )

    print("\n" + "=" * 60)

    print("Tests passed: 6/6")

    print(f"Total fraud amount: {total:,.2f}")

    print(
        f"Detected fraud amount: {detected:,.2f}"
    )

    print(
        f"Missed fraud amount: {missed:,.2f}"
    )

    print(
        "Fraud amount detection rate: "
        f"{summary['fraud_amount_detection_rate'] * 100:.2f}%"
    )

    print("FINANCIAL ANALYTICS PAGE: READY")

    print("=" * 60)


if __name__ == "__main__":

    run_analytics_tests()
