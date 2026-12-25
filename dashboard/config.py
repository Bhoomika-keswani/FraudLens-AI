"""
FraudLens-AI
Central Dashboard Configuration

Contains application settings, API endpoints,
theme colors, feature definitions and limits.
"""

import os
from pathlib import Path


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DASHBOARD_DIR = BASE_DIR / "dashboard"

VIEWS_DIR = DASHBOARD_DIR / "views"

REPORTS_DIR = BASE_DIR / "reports"

FIGURES_DIR = REPORTS_DIR / "figures"

STREAMLIT_DIR = BASE_DIR / ".streamlit"


# ============================================================
# 2. APPLICATION INFORMATION
# ============================================================

PROJECT_NAME = "FraudLens-AI"

APP_VERSION = "1.0.0"

APP_TITLE = "FraudLens-AI | Fraud Detection Dashboard"

APP_SUBTITLE = (
    "Intelligent Fraud Detection & Explainable AI"
)

APP_ICON = "🛡️"

APP_DESCRIPTION = (
    "An explainable machine learning system for "
    "credit card fraud detection, transaction analysis "
    "and model performance monitoring."
)

APP_LAYOUT = "wide"

SIDEBAR_STATE = "expanded"


# ============================================================
# 3. API CONFIGURATION
# ============================================================

API_BASE_URL = os.getenv(
    "FRAUDLENS_API_URL",
    "http://127.0.0.1:8000"
).rstrip("/")

API_TIMEOUT = 30

BATCH_API_TIMEOUT = 120

EXPLANATION_API_TIMEOUT = 60

HEALTH_CHECK_TIMEOUT = 5


# ============================================================
# 4. API ENDPOINTS
# ============================================================

API_ENDPOINTS = {
    "welcome": "/",
    "health": "/health",
    "model_info": "/model/info",
    "model_metrics": "/model/metrics",
    "predict": "/predict",
    "batch_predict": "/predict/batch",
    "explain": "/explain",
    "analytics_summary": "/analytics/summary",
    "global_features": "/analytics/features",
}

API_DOCS_URL = f"{API_BASE_URL}/docs"


# ============================================================
# 5. DASHBOARD NAVIGATION
# ============================================================

NAVIGATION_ITEMS = {
    "Overview": "🏠",
    "Fraud Detection": "🛡️",
    "Batch Analysis": "📂",
    "Explainable AI": "🧠",
    "Financial Analytics": "💰",
    "Model Performance": "📊",
    "About Project": "ℹ️",
}

DEFAULT_PAGE = "Overview"


# ============================================================
# 6. PROFESSIONAL DARK THEME
# ============================================================

COLORS = {
    "background": "#0B1120",
    "secondary_background": "#111827",
    "card_background": "#1E293B",
    "border": "#334155",

    "primary": "#38BDF8",
    "secondary": "#818CF8",

    "text": "#F8FAFC",
    "muted_text": "#94A3B8",

    "success": "#22C55E",
    "danger": "#EF4444",
    "warning": "#F59E0B",
    "info": "#38BDF8",

    "legitimate": "#22C55E",
    "fraud": "#EF4444",

    "low_risk": "#22C55E",
    "medium_risk": "#F59E0B",
    "high_risk": "#EF4444",

    "shap_positive": "#EF4444",
    "shap_negative": "#38BDF8",
    "shap_neutral": "#94A3B8",

    "true_positive": "#22C55E",
    "true_negative": "#38BDF8",
    "false_positive": "#F59E0B",
    "false_negative": "#EF4444",
}


# ============================================================
# 7. PLOTLY CHART CONFIGURATION
# ============================================================

PLOTLY_TEMPLATE = "plotly_dark"

CHART_HEIGHT = 400

SMALL_CHART_HEIGHT = 300

LARGE_CHART_HEIGHT = 550

CHART_COLOR_SEQUENCE = [
    "#38BDF8",
    "#818CF8",
    "#22C55E",
    "#F59E0B",
    "#EF4444",
    "#EC4899",
    "#14B8A6",
    "#A78BFA",
]


# ============================================================
# 8. TRANSACTION FEATURE CONFIGURATION
# ============================================================

PCA_FEATURES = [
    f"V{i}" for i in range(1, 29)
]

FEATURE_NAMES = [
    "Time",
    *PCA_FEATURES,
    "Amount",
]

NUMBER_OF_FEATURES = len(FEATURE_NAMES)

SCALED_COLUMNS = [
    "Time",
    "Amount",
]

TARGET_COLUMN = "Class"

OPTIONAL_COLUMNS = [
    "transaction_id",
]


# ============================================================
# 9. PREDICTION CONFIGURATION
# ============================================================

CLASS_LABELS = {
    0: "Legitimate",
    1: "Fraud",
}

RISK_LEVELS = [
    "Low",
    "Medium",
    "High",
]

RISK_COLORS = {
    "Low": COLORS["low_risk"],
    "Medium": COLORS["medium_risk"],
    "High": COLORS["high_risk"],
}

PREDICTION_COLORS = {
    "Legitimate": COLORS["legitimate"],
    "Fraud": COLORS["fraud"],
}


# ============================================================
# 10. BATCH ANALYSIS LIMITS
# ============================================================

MAX_BATCH_SIZE = 1000

MAX_UPLOAD_SIZE_MB = 10

MAX_UPLOAD_SIZE_BYTES = (
    MAX_UPLOAD_SIZE_MB * 1024 * 1024
)

ALLOWED_FILE_TYPES = ["csv"]


# ============================================================
# 11. EXPLAINABLE AI CONFIGURATION
# ============================================================

DEFAULT_SHAP_TOP_N = 10

DEFAULT_GLOBAL_TOP_N = 15

MIN_SHAP_FEATURES = 1

MAX_SHAP_FEATURES = NUMBER_OF_FEATURES

SHAP_EXPLAINER_NAME = "TreeExplainer"

SHAP_INTERPRETATION_NOTE = (
    "SHAP explains the behavior of the model, "
    "not the real-world cause of fraud."
)


# ============================================================
# 12. DISPLAY CONFIGURATION
# ============================================================

DECIMAL_PLACES = 2

SCORE_DECIMAL_PLACES = 6

SHAP_DECIMAL_PLACES = 8

CACHE_TTL_SECONDS = 60

MODEL_SCORE_NOTE = (
    "The fraud score is an uncalibrated model score "
    "and should not be interpreted as an exact "
    "probability of fraud."
)

HISTORICAL_ANALYTICS_NOTE = (
    "Analytics are based on the historical held-out "
    "test dataset, not live banking transactions."
)

PROJECT_DISCLAIMER = (
    "FraudLens-AI is an educational machine learning "
    "prototype. It is not a production banking system "
    "and should not be used as the sole basis for "
    "financial decisions."
)


# ============================================================
# 13. CONFIGURATION VALIDATION
# ============================================================

def validate_configuration():
    """Validate essential dashboard settings."""

    if NUMBER_OF_FEATURES != 30:
        raise ValueError(
            "Exactly 30 transaction features are required."
        )

    if len(set(FEATURE_NAMES)) != 30:
        raise ValueError(
            "Duplicate transaction features detected."
        )

    if len(PCA_FEATURES) != 28:
        raise ValueError(
            "Exactly 28 PCA features are required."
        )

    if len(API_ENDPOINTS) != 9:
        raise ValueError(
            "Exactly 9 API endpoints are expected."
        )

    if not API_BASE_URL.startswith(
        ("http://", "https://")
    ):
        raise ValueError(
            "Invalid API base URL."
        )

    if MAX_BATCH_SIZE != 1000:
        raise ValueError(
            "Batch size must match the backend limit."
        )

    if not (
        MIN_SHAP_FEATURES
        <= DEFAULT_SHAP_TOP_N
        <= MAX_SHAP_FEATURES
    ):
        raise ValueError(
            "Invalid default SHAP feature count."
        )

    if not (
        MIN_SHAP_FEATURES
        <= DEFAULT_GLOBAL_TOP_N
        <= MAX_SHAP_FEATURES
    ):
        raise ValueError(
            "Invalid global SHAP feature count."
        )

    if DEFAULT_PAGE not in NAVIGATION_ITEMS:
        raise ValueError(
            "Invalid default dashboard page."
        )

    for name, color in COLORS.items():

        if (
            not color.startswith("#")
            or len(color) != 7
        ):
            raise ValueError(
                f"Invalid color configuration: {name}"
            )

        try:
            int(color[1:], 16)

        except ValueError as error:
            raise ValueError(
                f"Invalid hexadecimal color: {name}"
            ) from error

    return True


# ============================================================
# 14. CONFIGURATION TEST
# ============================================================

def run_configuration_tests():
    """Run dashboard configuration checks."""

    print("=" * 65)
    print("FRAUDLENS-AI DASHBOARD CONFIGURATION")
    print("=" * 65)

    validate_configuration()

    print("\nConfiguration validation: PASSED")

    print("\nAPPLICATION INFORMATION")
    print("-" * 65)

    print(f"Project name: {PROJECT_NAME}")
    print(f"Application version: {APP_VERSION}")
    print(f"Dashboard layout: {APP_LAYOUT}")
    print(f"Default page: {DEFAULT_PAGE}")

    print("\nAPI CONFIGURATION")
    print("-" * 65)

    print(f"API base URL: {API_BASE_URL}")
    print(f"API endpoints: {len(API_ENDPOINTS)}")
    print(f"API timeout: {API_TIMEOUT} seconds")

    for name, endpoint in API_ENDPOINTS.items():
        print(f"{name}: {endpoint}")

    print("\nTRANSACTION CONFIGURATION")
    print("-" * 65)

    print(f"Total features: {NUMBER_OF_FEATURES}")
    print(f"PCA features: {len(PCA_FEATURES)}")
    print(f"Scaled columns: {SCALED_COLUMNS}")
    print(f"Maximum batch size: {MAX_BATCH_SIZE}")
    print(f"Maximum upload size: {MAX_UPLOAD_SIZE_MB} MB")

    print("\nEXPLAINABLE AI CONFIGURATION")
    print("-" * 65)

    print(f"SHAP explainer: {SHAP_EXPLAINER_NAME}")
    print(f"Default local features: {DEFAULT_SHAP_TOP_N}")
    print(f"Default global features: {DEFAULT_GLOBAL_TOP_N}")

    print("\nTHEME CONFIGURATION")
    print("-" * 65)

    print(f"Background: {COLORS['background']}")
    print(f"Primary color: {COLORS['primary']}")
    print(f"Plotly template: {PLOTLY_TEMPLATE}")
    print(f"Navigation pages: {len(NAVIGATION_ITEMS)}")

    print("\nPROJECT PATHS")
    print("-" * 65)

    print(f"Project directory: {BASE_DIR}")
    print(f"Dashboard directory: {DASHBOARD_DIR}")
    print(f"Views directory: {VIEWS_DIR}")

    print("\n" + "=" * 65)
    print("DASHBOARD CONFIGURATION: READY")
    print("API CONNECTION: NOT TESTED YET")
    print("NEXT STEP: API CLIENT DEVELOPMENT")
    print("=" * 65)


# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":
    run_configuration_tests()


# ============================================================
# END OF DASHBOARD CONFIGURATION
# ============================================================