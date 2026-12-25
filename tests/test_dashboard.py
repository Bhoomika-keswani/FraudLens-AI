"""
FraudLens-AI
Automated Dashboard Integration Tests

Tests Streamlit application startup, navigation,
page rendering and backend connectivity.
"""

from pathlib import Path

import pytest
import requests

from streamlit.testing.v1 import AppTest

from dashboard.config import API_BASE_URL


# ==================================================
# CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

APP_PATH = BASE_DIR / "dashboard" / "app.py"

TEST_TIMEOUT = 120

EXPECTED_PAGES = [
    "Overview",
    "Fraud Detection",
    "Batch Analysis",
    "Explainable AI",
    "Financial Analytics",
    "Model Performance",
    "About Project",
]


# ==================================================
# BACKEND READINESS
# ==================================================

@pytest.fixture(scope="module", autouse=True)
def verify_backend():

    try:

        response = requests.get(
            f"{API_BASE_URL}/health",
            timeout=10,
        )

        response.raise_for_status()

        health = response.json()

    except (requests.RequestException, ValueError) as exc:

        pytest.fail(
            f"Backend is unavailable: {exc}"
        )

    assert health["status"] == "healthy"

    assert health["model_loaded"] is True

    assert health["scaler_loaded"] is True

    assert health["shap_ready"] is True

    assert health["analytics_ready"] is True

    return health


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def assert_no_errors(app):

    exceptions = [
        str(element.value)
        for element in app.exception
    ]

    errors = [
        str(element.value)
        for element in app.error
    ]

    assert not exceptions, (
        f"Streamlit exceptions: {exceptions}"
    )

    assert not errors, (
        f"Dashboard errors: {errors}"
    )


def get_navigation(app):

    navigation_widgets = [
        widget
        for widget in app.sidebar.radio
        if widget.label == "Navigation"
    ]

    assert len(navigation_widgets) == 1, (
        "Expected exactly one navigation widget."
    )

    return navigation_widgets[0]


def open_page(app, page):

    assert page in EXPECTED_PAGES

    navigation = get_navigation(app)

    navigation.set_value(page)

    app.run(timeout=TEST_TIMEOUT)

    assert_no_errors(app)

    assert get_navigation(app).value == page

    return app


# ==================================================
# APPLICATION FIXTURE
# ==================================================

@pytest.fixture
def dashboard_app():

    assert APP_PATH.is_file(), (
        "Dashboard app.py not found."
    )

    app = AppTest.from_file(
        str(APP_PATH),
        default_timeout=TEST_TIMEOUT,
    )

    app.run()

    assert_no_errors(app)

    return app


# ==================================================
# APPLICATION STARTUP TESTS
# ==================================================

def test_dashboard_file_exists():

    assert APP_PATH.exists()

    assert APP_PATH.is_file()


def test_backend_health(verify_backend):

    assert verify_backend["status"] == "healthy"

    assert verify_backend["model_version"] == "1.0.0"


def test_dashboard_startup(dashboard_app):

    assert_no_errors(dashboard_app)

    assert len(dashboard_app.sidebar.radio) >= 1


def test_default_page(dashboard_app):

    navigation = get_navigation(dashboard_app)

    assert navigation.value == "Overview"


# ==================================================
# NAVIGATION TESTS
# ==================================================

def test_navigation_page_count(dashboard_app):

    navigation = get_navigation(dashboard_app)

    assert len(navigation.options) == 7


def test_navigation_page_names(dashboard_app):

    navigation = get_navigation(dashboard_app)

    for actual, expected in zip(
        navigation.options,
        EXPECTED_PAGES,
        strict=True,
    ):

        assert actual.endswith(expected), (
            f"Expected {expected}, received {actual}"
        )


# ==================================================
# INDIVIDUAL PAGE TESTS
# ==================================================

@pytest.mark.parametrize(
    "page",
    EXPECTED_PAGES,
)
def test_page_rendering(dashboard_app, page):

    app = open_page(
        dashboard_app,
        page,
    )

    assert_no_errors(app)

    placeholder_messages = [
        str(element.value)
        for element in app.markdown
    ]

    assert not any(
        "currently under development" in message.lower()
        for message in placeholder_messages
    )


# ==================================================
# NAVIGATION REGRESSION TESTS
# ==================================================

def test_sequential_navigation(dashboard_app):

    for page in EXPECTED_PAGES:

        open_page(
            dashboard_app,
            page,
        )


def test_reverse_navigation(dashboard_app):

    for page in reversed(EXPECTED_PAGES):

        open_page(
            dashboard_app,
            page,
        )


def test_return_to_overview(dashboard_app):

    open_page(
        dashboard_app,
        "About Project",
    )

    open_page(
        dashboard_app,
        "Overview",
    )

    assert (
        get_navigation(dashboard_app).value
        == "Overview"
    )


def test_dashboard_rerun(dashboard_app):

    open_page(
        dashboard_app,
        "Model Performance",
    )

    dashboard_app.run(
        timeout=TEST_TIMEOUT,
    )

    assert_no_errors(dashboard_app)

    assert (
        get_navigation(dashboard_app).value
        == "Model Performance"
    )


# ==================================================
# END OF TEST SUITE
# ==================================================