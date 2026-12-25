
"""FraudLens-AI - Live synthetic transaction monitoring."""

import math
import random
import time
from datetime import datetime

import pandas as pd
import streamlit as st

from dashboard.api_client import (
    FraudLensAPIClient,
    APIClientError,
    create_demo_transaction,
)


STATE_KEY = "fraudlens_live_monitor"
INTERVAL = 2
HISTORY_LIMIT = 50


def initial_state():
    return {
        "running": False,
        "total": 0,
        "flagged": 0,
        "history": [],
        "next_at": 0.0,
        "error": "",
    }


def generate_transaction(sequence, manual_amount=None, unusual=None):
    transaction = create_demo_transaction()
    rng = random.Random()

    if unusual is None:
        unusual = rng.random() < 0.25
    spread = 3.5 if unusual else 1.0

    features_found = 0
    amount = None

    for key in transaction:
        name = str(key).lower().replace("_", "")

        if name == "transactionid":
            prefix = "MANUAL" if manual_amount is not None else "LIVE"
            transaction[key] = f"{prefix}-{sequence:06d}"

        elif name == "time":
            transaction[key] = rng.uniform(0, 172792)
            features_found += 1

        elif name == "amount":
            amount = round(
                min(rng.lognormvariate(3.8, 1.2), 2000),
                2,
            )

            if manual_amount is not None:
                amount = round(float(manual_amount), 2)

            transaction[key] = amount
            features_found += 1

        elif (
            name.startswith("v")
            and name[1:].isdigit()
            and 1 <= int(name[1:]) <= 28
        ):
            transaction[key] = round(
                rng.gauss(0, spread), 6
            )
            features_found += 1

    if features_found != 30:
        raise ValueError(
            "Demo transaction feature structure needs verification."
        )

    return transaction, amount


def read_prediction(result):
    score = float(result["fraud_score"])

    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Invalid fraud score received.")

    for key in (
        "predicted_class",
        "prediction",
        "prediction_label",
        "is_fraud",
        "label",
    ):
        value = str(result.get(key, "")).strip().lower()

        if value in (
            "1", "true", "fraud",
            "fraudulent", "flagged as fraud"
        ):
            return score, True

        if value in (
            "0", "false", "legitimate",
            "non-fraud", "not fraud"
        ):
            return score, False

    raise ValueError(
        "Prediction response fields need verification: "
        + ", ".join(result.keys())
    )



# MANUAL_TRANSACTION_MODE

def process_transaction(state, manual_amount=None, unusual=None):
    sequence = state["total"] + 1
    manual = manual_amount is not None

    transaction, amount = generate_transaction(
        sequence,
        manual_amount=manual_amount,
        unusual=unusual,
    )

    with FraudLensAPIClient() as client:
        result = client.predict(transaction)

    score, flagged = read_prediction(result)

    prefix = "MANUAL" if manual else "LIVE"

    row = {
        "Transaction ID": f"{prefix}-{sequence:06d}",
        "Received At": datetime.now().strftime("%H:%M:%S"),
        "Source": "Manual" if manual else "Automatic",
        "Amount": amount,
        "Fraud Score": score,
        "Prediction": "Flagged as Fraud" if flagged else "Legitimate",
        "Risk Level": result.get("risk_level") or "Not provided",
    }

    state["total"] += 1
    state["flagged"] += int(flagged)
    state["history"].insert(0, row)
    state["history"] = state["history"][:HISTORY_LIMIT]

    return row


def render_live_monitor():

    if STATE_KEY not in st.session_state:
        st.session_state[STATE_KEY] = initial_state()

    state = st.session_state[STATE_KEY]

    st.title("Live Fraud Monitoring")

    st.caption(
        "Synthetic transaction stream powered by the actual "
        "trained Random Forest model through FastAPI."
    )

    st.info(
        "Simulation only. Transactions are not live banking "
        "records. Scores are uncalibrated model scores, "
        "not exact fraud probabilities."
    )


    st.subheader("Initiate a Transaction")

    st.caption(
        "Enter an amount and select a synthetic transaction scenario. "
        "The remaining model features are generated for demonstration."
    )

    with st.form("live_manual_transaction"):

        col1, col2 = st.columns(2)

        with col1:
            manual_amount = st.number_input(
                "Transaction Amount (dataset units)",
                min_value=0.01,
                value=100.00,
                step=10.00,
                format="%.2f",
            )

        with col2:
            scenario = st.selectbox(
                "Transaction Scenario",
                ["Normal", "Suspicious"],
            )

        submitted = st.form_submit_button(
            "Submit Transaction for Analysis",
            type="primary",
        )

    if submitted:
        state["manual_error"] = ""
        state["last_manual"] = None

        try:
            state["last_manual"] = process_transaction(
                state,
                manual_amount=manual_amount,
                unusual=(scenario == "Suspicious"),
            )

        except (APIClientError, ValueError, KeyError, TypeError) as error:
            state["manual_error"] = str(error)

    if state.get("manual_error"):
        st.error(state["manual_error"])

    manual_result = state.get("last_manual")

    if manual_result:
        if manual_result["Prediction"] == "Flagged as Fraud":
            st.error("FRAUD ALERT - Transaction flagged for review.")
        else:
            st.success("Transaction predicted as legitimate.")

        m1, m2, m3 = st.columns(3)

        m1.metric("Transaction ID", manual_result["Transaction ID"])
        m2.metric("Fraud Score", f"{manual_result['Fraud Score']:.6f}")
        m3.metric("Risk Level", manual_result["Risk Level"])

    st.divider()

    def start():
        state["running"] = True
        state["next_at"] = 0.0
        state["error"] = ""

    def pause():
        state["running"] = False

    def reset():
        state.clear()
        state.update(initial_state())

    left, middle, right = st.columns(3)

    with left:
        st.button(
            "Start / Resume",
            type="primary",
            disabled=state["running"],
            on_click=start,
            key="live_start",
        )

    with middle:
        st.button(
            "Pause Monitoring",
            disabled=not state["running"],
            on_click=pause,
            key="live_pause",
        )

    with right:
        st.button(
            "Reset Monitoring",
            on_click=reset,
            key="live_reset",
        )

    @st.fragment(
        run_every=INTERVAL if state["running"] else None
    )
    def live_feed():

        if (
            state["running"]
            and time.monotonic() >= state["next_at"]
        ):
            state["next_at"] = (
                time.monotonic() + INTERVAL
            )

            try:
                process_transaction(state)

            except (
                APIClientError,
                ValueError,
                KeyError,
                TypeError,
            ) as error:

                state["error"] = str(error)
                state["running"] = False
                st.rerun()

        if state["running"]:
            st.success(
                "LIVE - Receiving synthetic transactions"
            )
        else:
            st.warning("Monitoring paused")

        if state["error"]:
            st.error(state["error"])

        total = state["total"]
        flagged = state["flagged"]
        legitimate = total - flagged

        rate = (
            flagged / total * 100
            if total else 0
        )

        a, b, c, d = st.columns(4)

        a.metric("Total Transactions", total)
        b.metric("Predicted Legitimate", legitimate)
        c.metric("Flagged as Fraud", flagged)
        d.metric("Fraud Flag Rate", f"{rate:.2f}%")

        st.divider()

        st.subheader("Live Transaction Feed")

        if not state["history"]:
            st.caption(
                "Start automatic monitoring or submit a manual transaction."
            )
            return

        frame = pd.DataFrame(state["history"])

        if frame.iloc[0]["Prediction"] == "Flagged as Fraud":
            st.error(
                "Latest transaction flagged for review: "
                + frame.iloc[0]["Transaction ID"]
            )

        st.dataframe(
            frame,
            hide_index=True,
            width="stretch",
            column_config={
                "Amount": st.column_config.NumberColumn(
                    "Amount (dataset units)",
                    format="%.2f",
                ),
                "Fraud Score": st.column_config.NumberColumn(
                    "Model Fraud Score",
                    format="%.6f",
                ),
            },
        )

        st.caption(
            f"Showing the latest {len(frame)} transactions."
        )

        st.subheader("Live Fraud Score Trend")

        trend = frame.iloc[::-1].set_index(
            "Transaction ID"
        )

        st.line_chart(trend[["Fraud Score"]])

        st.download_button(
            "Download Recent Transactions",
            data=frame.to_csv(index=False),
            file_name="fraudlens_live_results.csv",
            mime="text/csv",
            key="live_download",
        )

    live_feed()
