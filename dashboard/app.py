
"""
FraudLens-AI
Main Streamlit Dashboard Application
"""

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import streamlit as st

from dashboard.config import (
    APP_TITLE,
    APP_ICON,
    APP_LAYOUT,
    SIDEBAR_STATE,
    NAVIGATION_ITEMS,
)

from dashboard.components import (
    apply_global_styles,
    render_sidebar_brand,
    render_footer,
    render_empty_state,
    render_backend_status,
)

from dashboard.api_client import (
    FraudLensAPIClient,
    APIClientError,
)

from dashboard.views.overview import render_overview
from dashboard.views.prediction import render_prediction
from dashboard.views.batch_analysis import render_batch_analysis
from dashboard.views.explainability import render_explainability
from dashboard.views.analytics import render_analytics
from dashboard.views.performance import render_performance
from dashboard.views.about import render_about
from dashboard.views.live_monitor import render_live_monitor

NAVIGATION_ITEMS = {**NAVIGATION_ITEMS, "Live Fraud Monitoring": "\U0001f4e1"}


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout=APP_LAYOUT,
    initial_sidebar_state=SIDEBAR_STATE,
)

apply_global_styles()


# ============================================================
# COMPACT SIDEBAR STYLING
# ============================================================

st.html("""
<style>

[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    gap: 0.35rem !important;
}

[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    padding-top: 0.5rem !important;
}

[data-testid="stSidebar"] hr {
    margin-top: 0.3rem !important;
    margin-bottom: 0.3rem !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] {
    margin-top: 0 !important;
    margin-bottom: 0 !important;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    margin-bottom: 0.25rem !important;
}

</style>
""")


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    render_sidebar_brand()

    # Dynamic backend health status

    try:
        with FraudLensAPIClient() as client:
            health = client.get_health()

        render_backend_status(health)

    except APIClientError:
        render_backend_status(None)

    st.divider()

    # Dashboard navigation

    selected_page = st.radio(
        "Navigation",
        options=list(NAVIGATION_ITEMS.keys()),
        format_func=lambda page: (
            f"{NAVIGATION_ITEMS[page]} {page}"
        ),
        label_visibility="collapsed",
    )

    st.divider()

    st.caption("FraudLens-AI | Version 1.0.0")
    st.caption("Machine Learning & Explainable AI")


# ============================================================
# PAGE ROUTING
# ============================================================

if selected_page == "Overview":

    render_overview()

elif selected_page == "Fraud Detection":

    render_prediction()

elif selected_page == "Batch Analysis":

    render_batch_analysis()

elif selected_page == "Explainable AI":

    render_explainability()

elif selected_page == "Financial Analytics":

    render_analytics()

elif selected_page == "Model Performance":

    render_performance()

elif selected_page == "About Project":

    render_about()

elif selected_page == "Live Fraud Monitoring":

    render_live_monitor()

else:

    render_empty_state(
        selected_page,
        "This dashboard page is currently under development.",
        NAVIGATION_ITEMS[selected_page],
    )


# ============================================================
# FOOTER
# ============================================================

render_footer()
