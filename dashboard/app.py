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
)

from dashboard.views.overview import render_overview

from dashboard.views.prediction import render_prediction

from dashboard.views.batch_analysis import render_batch_analysis

from dashboard.views.explainability import render_explainability

from dashboard.views.analytics import render_analytics

from dashboard.views.performance import render_performance

from dashboard.views.about import render_about


# PAGE CONFIGURATION

st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout=APP_LAYOUT,
    initial_sidebar_state=SIDEBAR_STATE,
)

apply_global_styles()


# SIDEBAR

with st.sidebar:

    render_sidebar_brand()

    st.divider()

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


# PAGE ROUTING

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

else:

    render_empty_state(
        selected_page,
        "This dashboard page is currently under development.",
        NAVIGATION_ITEMS[selected_page],
    )


# FOOTER

render_footer()