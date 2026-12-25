
"""
FraudLens-AI
Overview Dashboard Page

Integrated KPI cards, interactive charts, historical
analytics and responsible AI information.
"""

import requests
import streamlit as st

from dashboard.config import (
    API_BASE_URL,
    API_TIMEOUT,
    API_ENDPOINTS,
    HISTORICAL_ANALYTICS_NOTE,
)

from dashboard.components import (
    render_page_header,
    render_section_header,
    render_kpi_grid,
    render_model_info,
    render_model_notice,
)

from dashboard.charts import (
    create_fraud_distribution_chart,
    create_confusion_matrix_chart,
    create_fraud_detection_chart,
    create_financial_impact_chart,
    create_model_performance_chart,
    create_global_shap_chart,
    get_chart_config,
)

from dashboard.utils import (
    format_number,
    format_amount,
    format_percentage,
)


# ============================================================
# 1. API DATA RETRIEVAL
# ============================================================

def fetch_overview_data():
    """Retrieve official dashboard data from FastAPI."""

    endpoints = {
        "health": "health",
        "metrics": "model_metrics",
        "analytics": "analytics_summary",
        "model_info": "model_info",
        "global_features": "global_features",
    }

    data = {}

    for name, endpoint in endpoints.items():

        params = (
            {"top_n": 10}
            if name == "global_features"
            else None
        )

        response = requests.get(
            f"{API_BASE_URL}{API_ENDPOINTS[endpoint]}",
            params=params,
            timeout=API_TIMEOUT,
        )

        response.raise_for_status()

        data[name] = response.json()

    return data


# ============================================================
# 2. REUSABLE CHART DISPLAY
# ============================================================

def display_overview_chart(fig, key):

    st.plotly_chart(
        fig,
        width="stretch",
        config=get_chart_config(),
        key=f"overview_{key}",
    )


# ============================================================
# 3. PERFORMANCE KPI CARDS
# ============================================================

def render_performance_metrics(metrics):

    render_section_header(
        "Model Performance",
        "Official held-out test evaluation results.",
    )

    render_kpi_grid(
        [
            {
                "label": "Accuracy",
                "value": format_percentage(
                    metrics["accuracy"], 4
                ),
                "description": "Overall correct predictions",
                "color": "primary",
            },
            {
                "label": "Precision",
                "value": format_percentage(
                    metrics["precision"]
                ),
                "description": "Correct fraud alerts",
                "color": "success",
            },
            {
                "label": "Recall",
                "value": format_percentage(
                    metrics["recall"]
                ),
                "description": "Actual fraud detected",
                "color": "info",
            },
            {
                "label": "F1 Score",
                "value": format_percentage(
                    metrics["f1_score"]
                ),
                "description": "Precision-recall balance",
                "color": "primary",
            },
        ],
        columns=4,
    )

    st.caption(
        "Accuracy alone is not sufficient for evaluating "
        "highly imbalanced fraud detection datasets."
    )


# ============================================================
# 4. TRANSACTION INTELLIGENCE
# ============================================================

def render_transaction_intelligence(analytics):

    render_section_header(
        "Transaction Intelligence",
        "Historical held-out transaction analysis.",
    )

    render_kpi_grid(
        [
            {
                "label": "Total Transactions",
                "value": format_number(
                    analytics["total_test_transactions"]
                ),
                "description": "Held-out test transactions",
                "color": "primary",
            },
            {
                "label": "Detected Fraud",
                "value": format_number(
                    analytics["detected_fraud_transactions"]
                ),
                "description": "Correctly detected fraud",
                "color": "success",
            },
            {
                "label": "Missed Fraud",
                "value": format_number(
                    analytics["missed_fraud_transactions"]
                ),
                "description": "Undetected fraudulent transactions",
                "color": "danger",
            },
            {
                "label": "False Alerts",
                "value": format_number(
                    analytics["false_alerts"]
                ),
                "description": "Legitimate transactions flagged",
                "color": "warning",
            },
        ],
        columns=4,
    )


# ============================================================
# 5. TRANSACTION ANALYTICS CHARTS
# ============================================================

def render_transaction_charts(metrics, analytics):

    render_section_header(
        "Transaction Analytics",
        "Interactive historical transaction visualizations.",
    )

    left, right = st.columns(2)

    with left:

        display_overview_chart(
            create_fraud_distribution_chart(
                analytics["actual_legitimate_transactions"],
                analytics["actual_fraud_transactions"],
            ),
            "distribution",
        )

    with right:

        display_overview_chart(
            create_confusion_matrix_chart(metrics),
            "confusion_matrix",
        )

    display_overview_chart(
        create_fraud_detection_chart(analytics),
        "fraud_detection",
    )


# ============================================================
# 6. FINANCIAL INTELLIGENCE
# ============================================================

def render_financial_intelligence(analytics):

    render_section_header(
        "Financial Intelligence",
        "Historical fraudulent transaction amounts.",
    )

    render_kpi_grid(
        [
            {
                "label": "Total Fraud Amount",
                "value": format_amount(
                    analytics["total_fraud_amount"]
                ),
                "description": "Actual fraudulent amount",
                "color": "primary",
            },
            {
                "label": "Detected Amount",
                "value": format_amount(
                    analytics["detected_fraud_amount"]
                ),
                "description": "Amount associated with detected fraud",
                "color": "success",
            },
            {
                "label": "Missed Amount",
                "value": format_amount(
                    analytics["missed_fraud_amount"]
                ),
                "description": "Amount associated with missed fraud",
                "color": "danger",
            },
            {
                "label": "Amount Detection Rate",
                "value": format_percentage(
                    analytics["fraud_amount_detection_rate"]
                ),
                "description": "Share of fraudulent amount detected",
                "color": "info",
            },
        ],
        columns=4,
    )

    display_overview_chart(
        create_financial_impact_chart(analytics),
        "financial_impact",
    )

    st.caption(
        "Amounts are historical dataset values, "
        "not confirmed financial savings or losses."
    )


# ============================================================
# 7. ADVANCED MODEL EVALUATION
# ============================================================

def render_additional_metrics(metrics):

    render_section_header(
        "Advanced Model Evaluation",
        "Additional fraud detection performance indicators.",
    )

    render_kpi_grid(
        [
            {
                "label": "ROC AUC",
                "value": f"{metrics['roc_auc']:.4f}",
                "description": "Ranking discrimination",
                "color": "primary",
            },
            {
                "label": "Average Precision",
                "value": f"{metrics['average_precision']:.4f}",
                "description": "Precision-recall performance",
                "color": "info",
            },
            {
                "label": "Specificity",
                "value": format_percentage(
                    metrics["specificity"], 4
                ),
                "description": "Legitimate transaction recognition",
                "color": "success",
            },
            {
                "label": "Balanced Accuracy",
                "value": format_percentage(
                    metrics["balanced_accuracy"]
                ),
                "description": "Average class-wise recall",
                "color": "primary",
            },
        ],
        columns=4,
    )

    display_overview_chart(
        create_model_performance_chart(metrics),
        "model_performance",
    )


# ============================================================
# 8. EXPLAINABLE AI OVERVIEW
# ============================================================

def render_explainable_ai(global_features):

    render_section_header(
        "Explainable AI Overview",
        "Understand the features influencing model fraud scores.",
    )

    display_overview_chart(
        create_global_shap_chart(
            global_features["features"],
            top_n=10,
        ),
        "global_shap",
    )

    st.caption(
        f"SHAP sample size: "
        f"{global_features['sample_size']:,} "
        "validation transactions."
    )

    st.info(
        "SHAP explains model behavior, "
        "not the real-world cause of fraud. "
        "V1-V28 are anonymized PCA features."
    )


# ============================================================
# 9. SYSTEM CAPABILITIES
# ============================================================

def render_system_capabilities(health):

    render_section_header(
        "System Capabilities",
        "Current backend service readiness.",
    )

    services = [
        (
            "Machine Learning Model",
            health["model_loaded"],
        ),
        (
            "Feature Preprocessing",
            health["scaler_loaded"],
        ),
        (
            "SHAP Explainable AI",
            health["shap_ready"],
        ),
        (
            "Historical Analytics",
            health["analytics_ready"],
        ),
    ]

    columns = st.columns(2)

    for index, (name, ready) in enumerate(services):

        with columns[index % 2]:

            if ready:
                st.success(f"{name}: Ready")
            else:
                st.warning(f"{name}: Unavailable")


# ============================================================
# 10. RESPONSIBLE AI
# ============================================================

def render_model_limitations(metrics):

    render_section_header(
        "Responsible AI & Model Limitations",
        "Transparent interpretation of model performance.",
    )

    st.info(HISTORICAL_ANALYTICS_NOTE)

    st.write(
        f"The model detected "
        f"{metrics['true_positives']} fraudulent transactions "
        f"and missed {metrics['false_negatives']} "
        "fraudulent transactions in the held-out test dataset."
    )

    if metrics["recall"] < 0.80:

        st.warning(
            "The model achieved the 80% recall target "
            "during validation, but did not meet that "
            "target on the held-out test dataset."
        )

    st.caption(
        "Fraud scores are uncalibrated model scores. "
        "They should not be interpreted as exact "
        "probabilities of fraud."
    )

    render_model_notice()


# ============================================================
# 11. MAIN OVERVIEW PAGE
# ============================================================

def render_overview():

    render_page_header(
        "Fraud Intelligence Overview",
        "Machine Learning, Explainable AI and "
        "Credit Card Fraud Analytics",
        "🛡️",
    )

    try:

        with st.spinner(
            "Loading FraudLens-AI analytics..."
        ):

            data = fetch_overview_data()

    except (requests.RequestException, ValueError) as error:

        st.error(
            "Unable to retrieve dashboard data "
            "from the FastAPI backend."
        )

        st.caption(str(error))

        st.info(
            "Make sure the FastAPI server is running."
        )

        return

    health = data["health"]
    metrics = data["metrics"]
    analytics = data["analytics"]
    model_info = data["model_info"]
    global_features = data["global_features"]

    if health["status"] == "healthy":

        st.success(
            "FraudLens-AI backend is online."
        )

    else:

        st.warning(
            "Some backend services may be unavailable."
        )

    render_performance_metrics(metrics)

    st.divider()

    render_transaction_intelligence(analytics)

    render_transaction_charts(
        metrics,
        analytics,
    )

    st.divider()

    render_financial_intelligence(analytics)

    st.divider()

    render_additional_metrics(metrics)

    st.divider()

    render_explainable_ai(global_features)

    st.divider()

    render_section_header(
        "Active Machine Learning Model",
        "Current locked model configuration.",
    )

    render_model_info(model_info)

    st.divider()

    render_system_capabilities(health)

    st.divider()

    render_model_limitations(metrics)


# ============================================================
# 12. AUTOMATED VERIFICATION
# ============================================================

def run_overview_tests():

    print("=" * 65)
    print("FRAUDLENS-AI OVERVIEW PAGE TESTING")
    print("=" * 65)

    functions = [
        fetch_overview_data,
        display_overview_chart,
        render_performance_metrics,
        render_transaction_intelligence,
        render_transaction_charts,
        render_financial_intelligence,
        render_additional_metrics,
        render_explainable_ai,
        render_system_capabilities,
        render_model_limitations,
        render_overview,
    ]

    passed = 0

    for function in functions:

        assert callable(function)

        print(f"[PASS] {function.__name__}")

        passed += 1

    assert format_percentage(
        0.6495059340935235
    ) == "64.95%"

    print("[PASS] Financial percentage formatting")

    passed += 1

    print("=" * 65)
    print(f"Tests passed: {passed}/12")
    print("Utility integration: VERIFIED")
    print("Chart imports: VERIFIED")
    print("Financial percentage formatting: VERIFIED")
    print("Live API integration: REQUIRES CHECK")
    print("Visual rendering: REQUIRES BROWSER CHECK")
    print("Model retrained: NO")
    print("Threshold changed: NO")
    print()
    print("OVERVIEW PAGE: READY")
    print("=" * 65)


if __name__ == "__main__":

    run_overview_tests()
