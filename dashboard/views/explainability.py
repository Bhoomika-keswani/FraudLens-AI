"""
FraudLens-AI
Explainable AI Dashboard Page
"""

import pandas as pd
import requests
import streamlit as st

from dashboard.config import (
    API_BASE_URL,
    API_TIMEOUT,
    EXPLANATION_API_TIMEOUT,
    FEATURE_NAMES,
    MODEL_SCORE_NOTE,
    SHAP_INTERPRETATION_NOTE,
)

from dashboard.components import (
    render_page_header,
    render_section_header,
    render_kpi_grid,
    render_prediction_card,
    render_model_notice,
)

from dashboard.charts import (
    create_global_shap_chart,
    create_local_shap_chart,
    get_chart_config,
)


# ============================================================
# API FUNCTIONS
# ============================================================

def fetch_global_features(top_n=15):

    response = requests.get(
        f"{API_BASE_URL}/analytics/features",
        params={"top_n": top_n},
        timeout=API_TIMEOUT,
    )

    response.raise_for_status()

    return response.json()


def fetch_transaction_explanation(transaction, top_n=10):

    response = requests.post(
        f"{API_BASE_URL}/explain",
        json={
            "transaction": transaction,
            "top_n": top_n,
        },
        timeout=EXPLANATION_API_TIMEOUT,
    )

    response.raise_for_status()

    return response.json()


# ============================================================
# DEMO TRANSACTION
# ============================================================

def create_demo_transaction():

    transaction = {
        feature: 0.0
        for feature in FEATURE_NAMES
    }

    transaction["Time"] = 3600.0
    transaction["Amount"] = 150.0
    transaction["transaction_id"] = "XAI-DEMO-001"

    return transaction


# ============================================================
# GLOBAL EXPLAINABILITY
# ============================================================

def render_global_explainability():

    render_section_header(
        "Global Feature Importance",
        "Understand which features influence the model overall.",
    )

    top_n = st.slider(
        "Number of features",
        min_value=5,
        max_value=30,
        value=15,
        key="global_shap_top_n",
    )

    try:

        data = fetch_global_features(top_n)

    except requests.RequestException:

        st.error(
            "Unable to retrieve global SHAP data. "
            "Check whether the FastAPI backend is running."
        )

        return

    render_kpi_grid(
        [
            {
                "label": "Explainer",
                "value": data["explainer_type"],
                "description": "SHAP algorithm",
                "color": "primary",
            },
            {
                "label": "Sample Size",
                "value": f'{data["sample_size"]:,}',
                "description": "Explained transactions",
                "color": "info",
            },
            {
                "label": "Sample Source",
                "value": data["sample_source"],
                "description": "Historical dataset",
                "color": "primary",
            },
        ],
        columns=3,
    )

    figure = create_global_shap_chart(
        data["features"],
        top_n=top_n,
    )

    st.plotly_chart(
        figure,
        width="stretch",
        config=get_chart_config(),
        key="xai_global_chart",
    )

    st.caption(
        "Mean absolute SHAP values measure the average "
        "magnitude of each feature's contribution "
        "within the explained sample."
    )

    features = pd.DataFrame(data["features"])

    with st.expander("View Global Feature Importance Data"):

        st.dataframe(
            features,
            width="stretch",
            hide_index=True,
        )

    st.info(
        "V1–V28 are anonymized PCA features. "
        "Their original real-world meanings are unavailable."
    )


# ============================================================
# TRANSACTION INPUT
# ============================================================

def render_transaction_input():

    demo = create_demo_transaction()

    with st.form("xai_transaction_form"):

        transaction_id = st.text_input(
            "Transaction ID",
            value=demo["transaction_id"],
            max_chars=100,
        )

        col1, col2 = st.columns(2)

        with col1:

            time_value = st.number_input(
                "Transaction Time (seconds)",
                min_value=0.0,
                value=3600.0,
            )

        with col2:

            amount = st.number_input(
                "Transaction Amount",
                min_value=0.0,
                value=150.0,
            )

        transaction = {
            "Time": float(time_value),
            "Amount": float(amount),
        }

        with st.expander("Configure V1–V28 Features"):

            columns = st.columns(4)

            for index in range(1, 29):

                feature = f"V{index}"

                with columns[(index - 1) % 4]:

                    transaction[feature] = float(
                        st.number_input(
                            feature,
                            value=0.0,
                            format="%.8f",
                            key=f"xai_{feature}",
                        )
                    )

        if transaction_id.strip():

            transaction["transaction_id"] = (
                transaction_id.strip()
            )

        top_n = st.slider(
            "Number of feature contributions",
            min_value=1,
            max_value=30,
            value=10,
        )

        submitted = st.form_submit_button(
            "Generate SHAP Explanation",
            type="primary",
            width="stretch",
        )

    return submitted, transaction, top_n


# ============================================================
# LOCAL EXPLANATION RESULTS
# ============================================================

def render_explanation_results(explanation):

    render_section_header(
        "Transaction Explanation",
        "Feature-level contributions to the model decision.",
    )

    prediction = explanation["prediction"]

    render_prediction_card(prediction)

    st.divider()

    render_kpi_grid(
        [
            {
                "label": "Base Value",
                "value": f'{explanation["base_value"]:.8f}',
                "description": "SHAP reference score",
                "color": "info",
            },
            {
                "label": "Total Contribution",
                "value": (
                    f'{explanation["total_shap_contribution"]:+.8f}'
                ),
                "description": "Sum of all feature contributions",
                "color": "primary",
            },
            {
                "label": "Reconstructed Score",
                "value": (
                    f'{explanation["reconstructed_score"]:.8f}'
                ),
                "description": "Base value + SHAP contributions",
                "color": "success",
            },
        ],
        columns=3,
    )

    if explanation["additivity_verified"]:

        st.success(
            "SHAP additivity verified: feature contributions "
            "successfully reconstruct the model fraud score."
        )

    else:

        st.warning("SHAP additivity verification failed.")

    figure = create_local_shap_chart(explanation)

    st.plotly_chart(
        figure,
        width="stretch",
        config=get_chart_config(),
        key="xai_local_chart",
    )

    st.caption(
        "Red contributions increase the fraud score. "
        "Blue contributions decrease the fraud score."
    )

    render_section_header(
        "Feature Contribution Details",
        "Individual feature effects on the model score.",
    )

    contributions = pd.DataFrame(
        explanation["top_features"]
    )

    st.dataframe(
        contributions,
        width="stretch",
        hide_index=True,
    )

    st.caption(
        "Time and Amount model input values are scaled. "
        "The table displays the selected top contributions, "
        "while reconstruction uses all 30 features."
    )

    st.download_button(
        "Download SHAP Contributions",
        data=contributions.to_csv(index=False).encode("utf-8"),
        file_name="fraudlens_shap_explanation.csv",
        mime="text/csv",
        width="stretch",
    )

    st.metric(
        "Explanation Processing Time",
        f'{explanation["explanation_time_ms"]:.2f} ms',
    )

    with st.expander("SHAP Verification Details"):

        st.write(
            "**Explainer:**",
            explanation["explainer_type"],
        )

        st.write(
            "**Explained Class:**",
            explanation["explained_class"],
        )

        st.write(
            "**Additivity Error:**",
            explanation["additivity_error"],
        )

        st.json(explanation)

    st.info(SHAP_INTERPRETATION_NOTE)

    st.caption(MODEL_SCORE_NOTE)


# ============================================================
# LOCAL EXPLAINABILITY
# ============================================================

def render_local_explainability():

    render_section_header(
        "Individual Transaction Explanation",
        "Analyze why the model assigned a particular fraud score.",
    )

    st.info(
        "The default transaction is synthetic. "
        "You can modify its features to explore model behavior."
    )

    submitted, transaction, top_n = (
        render_transaction_input()
    )

    if submitted:

        st.session_state.pop("xai_result", None)
        st.session_state.pop("xai_analyzed_input", None)

        try:

            with st.spinner("Generating SHAP explanation..."):

                explanation = fetch_transaction_explanation(
                    transaction,
                    top_n,
                )

            st.session_state["xai_result"] = explanation

            st.session_state["xai_analyzed_input"] = (
                transaction.copy()
            )

        except requests.RequestException:

            st.error(
                "Explanation request failed. "
                "Check the transaction inputs and backend."
            )

    if "xai_result" in st.session_state:

        render_explanation_results(
            st.session_state["xai_result"]
        )

        with st.expander("Analyzed Transaction Input"):

            st.json(
                st.session_state["xai_analyzed_input"]
            )

        st.caption(
            "Displayed results correspond to the last "
            "successfully submitted transaction."
        )


# ============================================================
# MAIN PAGE
# ============================================================

def render_explainability():

    render_page_header(
        "Explainable AI",
        "Understand fraud detection decisions using SHAP.",
        "🧠",
    )

    st.info(
        "FraudLens-AI uses SHAP TreeExplainer to explain "
        "the behavior of its trained Random Forest model."
    )

    global_tab, local_tab = st.tabs(
        [
            "Global Explainability",
            "Individual Explanation",
        ]
    )

    with global_tab:

        render_global_explainability()

    with local_tab:

        render_local_explainability()

    st.divider()

    render_model_notice()


# ============================================================
# TESTING
# ============================================================

def run_explainability_tests():

    print("=" * 65)
    print("FRAUDLENS-AI EXPLAINABILITY PAGE TESTS")
    print("=" * 65)

    global_data = fetch_global_features(15)

    assert len(global_data["features"]) == 15

    print("[PASS] Global SHAP API")

    transaction = create_demo_transaction()

    assert all(
        feature in transaction
        for feature in FEATURE_NAMES
    )

    print("[PASS] Demo transaction generation")

    explanation = fetch_transaction_explanation(
        transaction,
        top_n=10,
    )

    assert len(explanation["top_features"]) == 10

    print("[PASS] Local SHAP API")

    assert explanation["additivity_verified"]

    assert abs(
        explanation["reconstructed_score"]
        - explanation["prediction"]["fraud_score"]
    ) <= 1e-6

    print("[PASS] SHAP additivity verification")

    global_chart = create_global_shap_chart(
        global_data["features"],
        top_n=15,
    )

    global_chart.to_json()

    print("[PASS] Global SHAP chart")

    local_chart = create_local_shap_chart(explanation)

    local_chart.to_json()

    print("[PASS] Local SHAP chart")

    print("-" * 65)

    print("Tests passed: 6/6")

    print(
        "Prediction:",
        explanation["prediction"]["prediction_label"],
    )

    print(
        "Fraud score:",
        explanation["prediction"]["fraud_score"],
    )

    print(
        "Base value:",
        explanation["base_value"],
    )

    print(
        "Additivity error:",
        explanation["additivity_error"],
    )

    print("EXPLAINABLE AI PAGE: READY")

    print("=" * 65)


if __name__ == "__main__":

    run_explainability_tests()