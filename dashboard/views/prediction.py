
"""
FraudLens-AI
Single Transaction Fraud Detection Page
"""

import requests
import streamlit as st

from dashboard.config import (
    API_BASE_URL,
    API_ENDPOINTS,
    API_TIMEOUT,
    PCA_FEATURES,
    MODEL_SCORE_NOTE,
)

from dashboard.components import (
    render_page_header,
    render_section_header,
    render_prediction_card,
    render_model_notice,
)

from dashboard.charts import (
    create_fraud_score_gauge,
    get_chart_config,
)

from dashboard.utils import (
    create_sample_transaction,
    validate_transaction,
    DashboardValidationError,
)


# ============================================================
# API PREDICTION
# ============================================================

def predict_transaction(transaction):

    validated = validate_transaction(transaction)

    response = requests.post(
        f"{API_BASE_URL}{API_ENDPOINTS['predict']}",
        json=validated,
        timeout=API_TIMEOUT,
    )

    response.raise_for_status()

    return response.json()


# ============================================================
# SESSION STATE
# ============================================================

def initialize_prediction_state():

    sample = create_sample_transaction()

    for feature, value in sample.items():

        key = f"prediction_input_{feature}"

        if key not in st.session_state:
            st.session_state[key] = value

    if "single_prediction_result" not in st.session_state:
        st.session_state["single_prediction_result"] = None

    if "single_prediction_input" not in st.session_state:
        st.session_state["single_prediction_input"] = None


def load_sample_transaction():

    sample = create_sample_transaction()

    for feature, value in sample.items():

        st.session_state[
            f"prediction_input_{feature}"
        ] = value

    st.session_state["single_prediction_result"] = None
    st.session_state["single_prediction_input"] = None


def reset_transaction():

    sample = create_sample_transaction(
        amount=0.0,
        time=0.0,
        transaction_id="",
    ) if False else {
        "transaction_id": "",
        "Time": 0.0,
        "Amount": 0.0,
        **{
            feature: 0.0
            for feature in PCA_FEATURES
        },
    }

    for feature, value in sample.items():

        st.session_state[
            f"prediction_input_{feature}"
        ] = value

    st.session_state["single_prediction_result"] = None
    st.session_state["single_prediction_input"] = None


# ============================================================
# TRANSACTION INPUT FORM
# ============================================================

def render_transaction_form():

    render_section_header(
        "Transaction Input",
        "Enter raw transaction features for model inference.",
    )

    left, right = st.columns(2)

    with left:

        st.button(
            "Load Demo Transaction",
            on_click=load_sample_transaction,
            width="stretch",
        )

    with right:

        st.button(
            "Reset Inputs",
            on_click=reset_transaction,
            width="stretch",
        )

    st.caption(
        "The demo transaction is synthetic and does not "
        "represent a real customer or guarantee a prediction."
    )

    with st.form("single_transaction_form"):

        transaction_id = st.text_input(
            "Transaction ID (Optional)",
            key="prediction_input_transaction_id",
            max_chars=100,
        )

        left, right = st.columns(2)

        with left:

            time_value = st.number_input(
                "Transaction Time (seconds)",
                min_value=0.0,
                step=1.0,
                format="%.2f",
                key="prediction_input_Time",
            )

        with right:

            amount = st.number_input(
                "Transaction Amount",
                min_value=0.0,
                step=1.0,
                format="%.2f",
                key="prediction_input_Amount",
            )

        transaction = {
            "Time": time_value,
            "Amount": amount,
        }

        if transaction_id.strip():

            transaction["transaction_id"] = (
                transaction_id.strip()
            )

        with st.expander(
            "Advanced Transaction Features (V1-V28)",
            expanded=False,
        ):

            st.info(
                "V1-V28 are anonymized PCA features. "
                "Enter original feature values without "
                "additional scaling."
            )

            columns = st.columns(4)

            for index, feature in enumerate(PCA_FEATURES):

                with columns[index % 4]:

                    transaction[feature] = st.number_input(
                        feature,
                        step=0.01,
                        format="%.8f",
                        key=f"prediction_input_{feature}",
                    )

        submitted = st.form_submit_button(
            "Analyze Transaction",
            type="primary",
            width="stretch",
        )

    return submitted, transaction


# ============================================================
# PREDICTION RESULT
# ============================================================

def render_prediction_result(prediction, transaction):

    render_section_header(
        "Transaction Analysis Result",
        "Prediction generated by the locked Random Forest model.",
    )

    left, right = st.columns(2)

    with left:

        render_prediction_card(prediction)

    with right:

        figure = create_fraud_score_gauge(
            prediction["fraud_score"],
            prediction["effective_threshold"],
        )

        st.plotly_chart(
            figure,
            width="stretch",
            config=get_chart_config(),
            key="single_prediction_gauge",
        )

        st.caption(MODEL_SCORE_NOTE)

    st.divider()

    render_section_header(
        "Analyzed Transaction",
        "Input values associated with the displayed result.",
    )

    left, middle, right = st.columns(3)

    left.metric(
        "Transaction ID",
        transaction.get("transaction_id", "Not provided"),
    )

    middle.metric(
        "Transaction Amount",
        f"{transaction['Amount']:,.2f}",
    )

    right.metric(
        "Transaction Time",
        f"{transaction['Time']:,.2f} s",
    )

    with st.expander("Model Decision Details"):

        st.write(
            "**Model:**",
            prediction["model_name"],
        )

        st.write(
            "**Model version:**",
            prediction["model_version"],
        )

        st.write(
            "**Decision threshold:**",
            prediction["decision_threshold"],
        )

        st.write(
            "**Effective threshold:**",
            prediction["effective_threshold"],
        )

        st.write(
            "**Score tolerance:**",
            prediction["score_tolerance"],
        )

        st.write(
            "**Score calibrated:** No"
        )

        st.json(prediction)

    with st.expander("Analyzed Input Features"):

        st.json(transaction)


# ============================================================
# MAIN FRAUD DETECTION PAGE
# ============================================================

def render_prediction():

    render_page_header(
        "Fraud Detection",
        "Analyze individual transactions using machine learning.",
        "🛡️",
    )

    initialize_prediction_state()

    st.info(
        "This page performs model inference through FastAPI. "
        "It does not connect to a live banking system."
    )

    submitted, transaction = render_transaction_form()

    if submitted:

        st.session_state["single_prediction_result"] = None
        st.session_state["single_prediction_input"] = None

        try:

            validated = validate_transaction(transaction)

            with st.spinner("Analyzing transaction..."):

                prediction = predict_transaction(validated)

            st.session_state[
                "single_prediction_result"
            ] = prediction

            st.session_state[
                "single_prediction_input"
            ] = validated

            st.success(
                "Transaction analysis completed."
            )

        except DashboardValidationError as error:

            st.error(f"Invalid input: {error}")

        except requests.Timeout:

            st.error(
                "Prediction request timed out. Please retry."
            )

        except requests.ConnectionError:

            st.error(
                "Unable to connect to FastAPI. "
                "Check that the backend is running."
            )

        except requests.HTTPError as error:

            st.error(
                f"Backend rejected the request: "
                f"{error.response.status_code}"
            )

        except (requests.RequestException, ValueError):

            st.error(
                "Unable to complete transaction analysis."
            )

    result = st.session_state["single_prediction_result"]

    analyzed_input = st.session_state[
        "single_prediction_input"
    ]

    if result is not None and analyzed_input is not None:

        st.divider()

        render_prediction_result(
            result,
            analyzed_input,
        )

    else:

        st.caption(
            "Submit a transaction to view its prediction."
        )

    st.divider()

    render_model_notice()


# ============================================================
# API INTEGRATION TESTS
# ============================================================

def run_prediction_tests():

    print("=" * 65)
    print("FRAUDLENS-AI PREDICTION PAGE TESTING")
    print("=" * 65)

    sample = create_sample_transaction()

    result = predict_transaction(sample)

    assert result["prediction"] in (0, 1)

    print("[PASS] Prediction API integration")

    assert 0 <= result["fraud_score"] <= 1

    print("[PASS] Fraud score validation")

    expected = int(
        result["fraud_score"]
        >= result["effective_threshold"]
    )

    assert result["prediction"] == expected

    print("[PASS] Decision threshold consistency")

    assert result["prediction_label"] == (
        "Fraud" if expected == 1 else "Legitimate"
    )

    print("[PASS] Prediction label consistency")

    assert result["risk_level"] in (
        "Low", "Medium", "High"
    )

    print("[PASS] Risk level validation")

    assert result["model_name"] == "Random Forest"

    print("[PASS] Locked model verification")

    assert result["model_version"] == "1.0.0"

    print("[PASS] Model version verification")

    assert result["score_calibrated"] is False

    print("[PASS] Score calibration status")

    figure = create_fraud_score_gauge(
        result["fraud_score"],
        result["effective_threshold"],
    )

    assert len(figure.data) > 0

    print("[PASS] Fraud score gauge generation")

    try:

        predict_transaction({
            **sample,
            "Amount": -100.0,
        })

    except DashboardValidationError:

        print("[PASS] Invalid transaction rejection")

    else:

        raise AssertionError(
            "Invalid transaction was accepted."
        )

    print("=" * 65)
    print("Tests passed: 10/10")
    print(f"Prediction: {result['prediction_label']}")
    print(f"Fraud score: {result['fraud_score']:.8f}")
    print(f"Risk level: {result['risk_level']}")
    print("Model retrained: NO")
    print("Threshold changed: NO")
    print("FRAUD DETECTION PAGE: READY")
    print("=" * 65)


if __name__ == "__main__":

    run_prediction_tests()
