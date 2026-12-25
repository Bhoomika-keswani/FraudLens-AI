
"""
FraudLens-AI
Reusable Dashboard UI Components

Updated version:
- Direct HTML rendering using st.html()
- Corrected KPI card rendering
- Corrected backend status indicators
- Safe dynamic HTML content
- Reusable dashboard components
- Component validation tests
"""

import math
from html import escape
from typing import Any

import streamlit as st

from dashboard.config import (
    COLORS,
    PROJECT_NAME,
    APP_VERSION,
    MODEL_SCORE_NOTE,
    PROJECT_DISCLAIMER,
    SHAP_INTERPRETATION_NOTE,
)

from dashboard.api_client import (
    APIClientError,
    APIConnectionError,
    APITimeoutError,
    APIValidationError,
    APIResponseError,
)


# ============================================================
# 1. UI COLOR CONFIGURATION
# ============================================================

UI_COLORS = {
    "background": COLORS["background"],
    "primary": COLORS["primary"],
    "surface": "#111C2E",
    "border": "#334155",
    "text": "#F8FAFC",
    "muted": "#94A3B8",
    "success": "#22C55E",
    "danger": "#F87171",
    "warning": "#FBBF24",
    "info": "#38BDF8",
}


# ============================================================
# 2. SAFE HTML TEXT
# ============================================================

def safe_text(value: Any) -> str:
    """Escape dynamic text before inserting it into HTML."""

    return escape(str(value), quote=True)


# ============================================================
# 3. GLOBAL DASHBOARD STYLING
# ============================================================

def apply_global_styles():
    """Apply shared dashboard CSS styling."""

    st.html(
        f"""
        <style>

        .block-container {{
            padding-top: 2rem;
            padding-bottom: 2rem;
            max-width: 1500px;
        }}

        .fl-page-header {{
            margin-bottom: 24px;
            padding-bottom: 18px;
            border-bottom: 1px solid
                {UI_COLORS["border"]};
        }}

        .fl-page-title {{
            color: {UI_COLORS["text"]};
            font-size: 32px;
            font-weight: 750;
            line-height: 1.3;
            margin-bottom: 6px;
            overflow-wrap: anywhere;
        }}

        .fl-page-description {{
            color: {UI_COLORS["muted"]};
            font-size: 15px;
            line-height: 1.6;
        }}

        .fl-kpi-card {{
            background: {UI_COLORS["surface"]};
            border: 1px solid
                {UI_COLORS["border"]};
            border-radius: 14px;
            padding: 20px;
            min-height: 145px;
            margin-bottom: 12px;
            box-sizing: border-box;
            width: 100%;
        }}

        .fl-kpi-label {{
            color: {UI_COLORS["muted"]};
            font-size: 13px;
            font-weight: 500;
            margin-bottom: 12px;
            overflow-wrap: anywhere;
        }}

        .fl-kpi-value {{
    font-size: clamp(16px, 1.5vw, 26px);
    font-weight: 750;
    line-height: 1.3;
    overflow-wrap: break-word;
    word-break: normal;
    font-variant-numeric: tabular-nums;
}}

        .fl-kpi-description {{
            color: {UI_COLORS["muted"]};
            font-size: 12px;
            margin-top: 10px;
            line-height: 1.5;
            overflow-wrap: anywhere;
        }}

        .fl-section-title {{
            color: {UI_COLORS["text"]};
            font-size: 22px;
            font-weight: 650;
            margin-top: 22px;
            margin-bottom: 6px;
        }}

        .fl-status {{
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 8px 13px;
            border-radius: 8px;
            font-size: 13px;
            font-weight: 600;
            margin-bottom: 10px;
            max-width: 100%;
            box-sizing: border-box;
        }}

        .fl-status-dot {{
            width: 9px;
            height: 9px;
            border-radius: 50%;
            display: inline-block;
            flex-shrink: 0;
        }}

        .fl-prediction-card {{
            background: {UI_COLORS["surface"]};
            border: 1px solid
                {UI_COLORS["border"]};
            border-radius: 14px;
            padding: 24px;
            margin-bottom: 16px;
            box-sizing: border-box;
        }}

        .fl-prediction-title {{
            font-size: 26px;
            font-weight: 750;
            margin-bottom: 10px;
            overflow-wrap: anywhere;
        }}

        .fl-score-track {{
            height: 16px;
            background: #334155;
            border-radius: 10px;
            position: relative;
            margin-top: 18px;
            margin-bottom: 16px;
        }}

        .fl-score-fill {{
            height: 100%;
            border-radius: 10px;
        }}

        .fl-threshold-marker {{
            position: absolute;
            top: -5px;
            height: 26px;
            width: 3px;
            background: #FFFFFF;
            border-radius: 2px;
        }}

        .fl-brand {{
            font-size: 25px;
            font-weight: 800;
            color: {UI_COLORS["primary"]};
            margin-bottom: 5px;
            overflow-wrap: anywhere;
        }}

        .fl-footer {{
            text-align: center;
            color: {UI_COLORS["muted"]};
            font-size: 12px;
            padding-top: 20px;
            margin-top: 30px;
            border-top: 1px solid
                {UI_COLORS["border"]};
            line-height: 1.8;
        }}

        @media (max-width: 768px) {{

            .fl-page-title {{
                font-size: 25px;
            }}

            .fl-kpi-card {{
                padding: 16px;
                min-height: 120px;
            }}

            .fl-kpi-value {{
                font-size: 18px;
            }}

            .fl-prediction-card {{
                padding: 16px;
            }}

            .fl-prediction-title {{
                font-size: 22px;
            }}

        }}

        </style>
        """
    )


# ============================================================
# 4. PAGE HEADER
# ============================================================

def render_page_header(
    title: str,
    description: str = "",
    icon: str = "",
):
    """Render a consistent page heading."""

    heading = f"{icon} {title}".strip()

    st.html(
        f"""
        <div class="fl-page-header">

            <div class="fl-page-title">
                {safe_text(heading)}
            </div>

            <div class="fl-page-description">
                {safe_text(description)}
            </div>

        </div>
        """
    )


# ============================================================
# 5. SECTION HEADER
# ============================================================

def render_section_header(
    title: str,
    description: str = "",
):
    """Render a section heading."""

    st.html(
        f"""
        <div class="fl-section-title">
            {safe_text(title)}
        </div>
        """
    )

    if description:

        st.caption(description)


# ============================================================
# 6. KPI METRIC CARD
# ============================================================

def render_kpi_card(
    label: str,
    value: Any,
    description: str = "",
    color: str = "primary",
):
    """Render a reusable KPI card."""

    accent = UI_COLORS.get(
        color,
        UI_COLORS["primary"],
    )

    st.html(
        f"""
        <div class="fl-kpi-card"
             style="border-top: 3px solid {accent};">

            <div class="fl-kpi-label">
                {safe_text(label)}
            </div>

            <div class="fl-kpi-value"
                 style="color: {accent};">
                {safe_text(value)}
            </div>

            <div class="fl-kpi-description">
                {safe_text(description)}
            </div>

        </div>
        """
    )


# ============================================================
# 7. MULTIPLE KPI CARDS
# ============================================================

def render_kpi_grid(
    metrics: list[dict],
    columns: int = 4,
):
    """Display KPI cards in multiple columns."""

    if not metrics:

        return

    if (
        isinstance(columns, bool)
        or not isinstance(columns, int)
        or not 1 <= columns <= 6
    ):

        raise ValueError(
            "KPI columns must be an integer "
            "between 1 and 6."
        )

    for start in range(0, len(metrics), columns):

        group = metrics[start:start + columns]

        layout = st.columns(columns)

        for column, metric in zip(layout, group):

            with column:

                render_kpi_card(
                    label=metric["label"],
                    value=metric["value"],
                    description=metric.get(
                        "description",
                        "",
                    ),
                    color=metric.get(
                        "color",
                        "primary",
                    ),
                )


# ============================================================
# 8. BACKEND STATUS INDICATOR
# ============================================================

def render_backend_status(
    health: dict | None,
):
    """Display backend availability."""

    if health is None:

        label = "API Offline"
        color = UI_COLORS["danger"]

    elif (
        health.get("status") == "healthy"
        and health.get("model_loaded") is True
        and health.get("scaler_loaded") is True
        and health.get("shap_ready") is True
        and health.get("analytics_ready") is True
    ):

        label = "API Online"
        color = UI_COLORS["success"]

    elif health.get("status") == "unhealthy":

        label = "API Unhealthy"
        color = UI_COLORS["danger"]

    else:

        label = "API Degraded"
        color = UI_COLORS["warning"]

    st.html(
        f"""
        <div class="fl-status"
             style="
                color: {color};
                background: {color}15;
                border: 1px solid {color}40;
             ">

            <span class="fl-status-dot"
                  style="background: {color};">
            </span>

            {safe_text(label)}

        </div>
        """
    )


# ============================================================
# 9. RISK LEVEL INDICATOR
# ============================================================

def render_risk_badge(
    risk_level: str,
):
    """Display heuristic model risk category."""

    risk_colors = {
        "Low": UI_COLORS["success"],
        "Medium": UI_COLORS["warning"],
        "High": UI_COLORS["danger"],
    }

    color = risk_colors.get(
        risk_level,
        UI_COLORS["muted"],
    )

    st.html(
        f"""
        <div class="fl-status"
             style="
                color: {color};
                background: {color}15;
                border: 1px solid {color}40;
             ">

            <span class="fl-status-dot"
                  style="background: {color};">
            </span>

            {safe_text(risk_level)} Risk

        </div>
        """
    )


# ============================================================
# 10. SCORE VALIDATION
# ============================================================

def validate_score(value: float) -> float:
    """Validate a finite score between zero and one."""

    if isinstance(value, bool):

        raise ValueError(
            "Boolean is not a valid score."
        )

    try:

        value = float(value)

    except (
        TypeError,
        ValueError,
        OverflowError,
    ) as error:

        raise ValueError(
            "Score must be numeric."
        ) from error

    if not math.isfinite(value):

        raise ValueError(
            "Score must be finite."
        )

    if not 0 <= value <= 1:

        raise ValueError(
            "Score must be between 0 and 1."
        )

    return value


# ============================================================
# 11. FRAUD SCORE VISUALIZATION
# ============================================================

def render_fraud_score_bar(
    score: float,
    threshold: float,
):
    """Visualize model score and effective threshold."""

    score = validate_score(score)

    threshold = validate_score(threshold)

    score_percent = score * 100

    threshold_percent = threshold * 100

    color = (
        UI_COLORS["danger"]
        if score >= threshold
        else UI_COLORS["success"]
    )

    st.html(
        f"""
        <div class="fl-kpi-card">

            <div class="fl-kpi-label">
                Model Fraud Score
            </div>

            <div class="fl-kpi-value"
                 style="color: {color};">

                {score:.6f}

            </div>

            <div class="fl-score-track"
                 role="img"
                 aria-label="Fraud score {score:.6f},
                 effective threshold {threshold:.12f}">

                <div class="fl-score-fill"
                     style="
                        width: {score_percent:.8f}%;
                        background: {color};
                     ">
                </div>

                <div class="fl-threshold-marker"
                     style="
                        left: {threshold_percent:.8f}%;
                        transform: translateX(-50%);
                     ">
                </div>

            </div>

            <div style="
                display: flex;
                justify-content: space-between;
                color: {UI_COLORS["muted"]};
                font-size: 12px;
            ">

                <span>0.0</span>

                <span>1.0</span>

            </div>

            <div class="fl-kpi-description">

                Effective threshold:
                {threshold:.12f}

            </div>

            <div class="fl-kpi-description">

                White marker = effective decision threshold

            </div>

        </div>
        """
    )

    st.caption(MODEL_SCORE_NOTE)


# ============================================================
# 12. PREDICTION RESULT CARD
# ============================================================

def render_prediction_card(
    prediction: dict,
):
    """Display transaction prediction results."""

    is_fraud = prediction["prediction"] == 1

    color = (
        UI_COLORS["danger"]
        if is_fraud
        else UI_COLORS["success"]
    )

    title = (
        "Potential Fraud Detected"
        if is_fraud
        else "Predicted Legitimate"
    )

    description = (
        "The model flagged this transaction "
        "for further investigation."
        if is_fraud
        else
        "The model did not flag this transaction. "
        "This does not guarantee that it is safe."
    )

    transaction_id = (
        prediction.get("transaction_id")
        or "Not provided"
    )

    st.html(
        f"""
        <div class="fl-prediction-card"
             style="border-left: 5px solid {color};">

            <div class="fl-prediction-title"
                 style="color: {color};">

                {safe_text(title)}

            </div>

            <div class="fl-page-description">

                {safe_text(description)}

            </div>

            <div class="fl-kpi-description">

                Transaction ID:
                {safe_text(transaction_id)}

            </div>

        </div>
        """
    )

    render_risk_badge(
        prediction["risk_level"]
    )

    render_fraud_score_bar(
        score=prediction["fraud_score"],
        threshold=prediction["effective_threshold"],
    )

    render_kpi_grid(
        [
            {
                "label": "Prediction",
                "value": prediction["prediction_label"],
                "color": (
                    "danger"
                    if is_fraud
                    else "success"
                ),
            },
            {
                "label": "Processing Time",
                "value": (
                    f"{prediction['processing_time_ms']:.2f}"
                    " ms"
                ),
                "description": "Backend processing time",
            },
            {
                "label": "Model",
                "value": prediction["model_name"],
                "description": (
                    f"Version {prediction['model_version']}"
                ),
            },
        ],
        columns=1,
    )

    st.caption(
        "Risk categories are heuristic model-score "
        "bands, not calibrated risk estimates."
    )


# ============================================================
# 13. MODEL INFORMATION
# ============================================================

def render_model_info(
    model_info: dict,
):
    """Display the deployed model configuration."""

    render_section_header(
        "Model Information",
        "Current locked model configuration",
    )

    render_kpi_grid(
        [
            {
                "label": "Model",
                "value": model_info["model_name"],
            },
            {
                "label": "Version",
                "value": model_info["model_version"],
            },
            {
                "label": "Input Features",
                "value": model_info["number_of_features"],
            },
            {
                "label": "Decision Threshold",
                "value": (
                    f"{model_info['decision_threshold']:.6f}"
                ),
                "color": "warning",
            },
        ],
        columns=4,
    )

    st.write(
        "**Selection strategy:**",
        model_info["selection_strategy"],
    )

    st.write(
        "**Scaled columns:**",
        ", ".join(model_info["scaled_columns"]),
    )

    st.write(
        "**Effective threshold:**",
        f"{model_info['effective_threshold']:.15f}",
    )

    st.write(
        "**Score calibrated:**",
        "Yes"
        if model_info["score_calibrated"]
        else "No",
    )

    with st.expander("Model artifact SHA-256"):

        st.code(
            model_info["model_bundle_sha256"],
            language="text",
        )


# ============================================================
# 14. API ERROR HANDLING
# ============================================================

def render_api_error(
    error: Exception,
):
    """Display user-friendly API error messages."""

    if isinstance(error, APIConnectionError):

        st.error(
            "Cannot connect to the FraudLens-AI backend."
        )

        st.info(
            "Check whether the FastAPI server is running. "
            "If it is stopped, start it using this command."
        )

        st.code(
            "python -m uvicorn api.main:app "
            "--host 127.0.0.1 --port 8000",
            language="powershell",
        )

    elif isinstance(error, APITimeoutError):

        st.warning(
            "The backend took too long to respond. "
            "Please try again."
        )

    elif isinstance(error, APIValidationError):

        st.error(
            f"Invalid input: {error.message}"
        )

    elif isinstance(error, APIResponseError):

        st.error(
            f"Backend response error: {error.message}"
        )

        if error.status_code is not None:

            st.caption(
                f"HTTP status: {error.status_code}"
            )

    elif isinstance(error, APIClientError):

        st.error(error.message)

    else:

        st.error(
            "An unexpected application error occurred."
        )


# ============================================================
# 15. EMPTY STATE
# ============================================================

def render_empty_state(
    title: str,
    description: str,
    icon: str = "📋",
):
    """Display a placeholder before results exist."""

    with st.container(border=True):

        st.html(
            f"""
            <div style="padding: 12px;">

                <h3 style="
                    color: {UI_COLORS["text"]};
                    margin-bottom: 8px;
                ">

                    {safe_text(icon)}
                    {safe_text(title)}

                </h3>

                <div class="fl-page-description">

                    {safe_text(description)}

                </div>

            </div>
            """
        )


# ============================================================
# 16. MODEL LIMITATION NOTICE
# ============================================================

def render_model_notice():
    """Display responsible model-use information."""

    st.info(
        PROJECT_DISCLAIMER
        + "\n\n"
        + MODEL_SCORE_NOTE
        + "\n\n"
        + SHAP_INTERPRETATION_NOTE
    )


# ============================================================
# 17. SIDEBAR BRANDING
# ============================================================

def render_sidebar_brand():
    """Render consistent sidebar branding."""

    st.html(
        f"""
        <div class="fl-brand">

            🛡️ {safe_text(PROJECT_NAME)}

        </div>

        <div class="fl-page-description">

            Fraud Intelligence Platform

        </div>
        """
    )

    st.caption(
        "Machine Learning · Explainable AI"
    )

    st.divider()


# ============================================================
# 18. DASHBOARD FOOTER
# ============================================================

def render_footer():
    """Display dashboard project information."""

    st.html(
        f"""
        <div class="fl-footer">

            <strong>
                {safe_text(PROJECT_NAME)}
            </strong>

            <br>

            Explainable Credit Card Fraud Detection

            <br>

            Machine Learning · FastAPI · Streamlit · SHAP

            <br>

            Educational Research Prototype |
            Version {safe_text(APP_VERSION)}

        </div>
        """
    )


# ============================================================
# 19. COMPONENT VALIDATION TESTS
# ============================================================

def run_component_tests():
    """Validate non-visual component functionality."""

    print("=" * 65)
    print("FRAUDLENS-AI UI COMPONENT TESTS")
    print("=" * 65)

    # --------------------------------------------------------
    # TEST 1: Color configuration
    # --------------------------------------------------------

    print("\nTEST 1: UI color configuration")

    for name, color in UI_COLORS.items():

        assert isinstance(color, str)

        assert color.startswith("#")

        assert len(color) == 7

        int(color[1:], 16)

    print("Configured colors:", len(UI_COLORS))
    print("TEST 1: PASSED")

    # --------------------------------------------------------
    # TEST 2: HTML escaping
    # --------------------------------------------------------

    print("\nTEST 2: HTML text escaping")

    result = safe_text(
        '<script>alert("test")</script>'
    )

    assert "<script>" not in result

    assert "&lt;script&gt;" in result

    assert "&quot;" in result

    print("Dynamic HTML text safely escaped.")
    print("TEST 2: PASSED")

    # --------------------------------------------------------
    # TEST 3: Valid score boundaries
    # --------------------------------------------------------

    print("\nTEST 3: Valid fraud scores")

    for score in [
        0.0,
        0.25,
        0.5,
        0.75,
        1.0,
    ]:

        assert validate_score(score) == score

    print("Valid scores accepted.")
    print("TEST 3: PASSED")

    # --------------------------------------------------------
    # TEST 4: Invalid scores
    # --------------------------------------------------------

    print("\nTEST 4: Invalid fraud scores")

    invalid_scores = [
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        None,
        "invalid",
    ]

    for score in invalid_scores:

        try:

            validate_score(score)

        except ValueError:

            pass

        else:

            raise AssertionError(
                f"Invalid score accepted: {score}"
            )

    print("Invalid scores correctly rejected.")
    print("TEST 4: PASSED")

    # --------------------------------------------------------
    # TEST 5: Component availability
    # --------------------------------------------------------

    print("\nTEST 5: Component availability")

    components = [
        apply_global_styles,
        render_page_header,
        render_section_header,
        render_kpi_card,
        render_kpi_grid,
        render_backend_status,
        render_risk_badge,
        render_fraud_score_bar,
        render_prediction_card,
        render_model_info,
        render_api_error,
        render_empty_state,
        render_model_notice,
        render_sidebar_brand,
        render_footer,
    ]

    assert all(
        callable(component)
        for component in components
    )

    assert len(components) == 15

    print("Reusable UI functions:", len(components))
    print("TEST 5: PASSED")

    # --------------------------------------------------------
    # TEST 6: Direct HTML rendering support
    # --------------------------------------------------------

    print("\nTEST 6: Direct HTML rendering support")

    assert hasattr(st, "html")

    assert callable(st.html)

    print("Streamlit version:", st.__version__)
    print("st.html() is available.")
    print("TEST 6: PASSED")

    # --------------------------------------------------------
    # FINAL TEST SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("UI COMPONENT TEST SUMMARY")
    print("=" * 65)

    print("Tests passed: 6/6")
    print("Color configuration: VERIFIED")
    print("HTML escaping: VERIFIED")
    print("Score validation: VERIFIED")
    print("Reusable UI functions: 15")
    print("Direct HTML rendering support: VERIFIED")
    print("Visual rendering: REQUIRES BROWSER CHECK")
    print("Model retrained: NO")
    print("Threshold changed: NO")

    print("\nREUSABLE UI COMPONENTS: READY")
    print("NEXT STEP: VISUAL COMPONENT VERIFICATION")
    print("=" * 65)


# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    run_component_tests()


# ============================================================
# END OF REUSABLE UI COMPONENTS
# ============================================================
