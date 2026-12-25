"""
FraudLens-AI
Automated API Integration Tests

Tests:
- System health
- Model configuration
- Official test metrics
- Single transaction prediction
- Batch prediction
- SHAP explanations
- Historical analytics
- Input validation
- Model artifact integrity
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fastapi.testclient import TestClient

from api.main import app


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_BUNDLE_PATH = (
    BASE_DIR / "models" / "fraudlens_model_bundle.joblib"
)

EVALUATION_PATH = (
    BASE_DIR / "reports" / "final_evaluation_results.json"
)

TEST_FEATURES_PATH = (
    BASE_DIR / "data" / "processed" / "X_test.csv"
)

TEST_PREDICTIONS_PATH = (
    BASE_DIR / "reports" / "final_test_predictions.csv"
)

EXPECTED_THRESHOLD = 0.23978332939253544

EXPECTED_TOLERANCE = 1e-12

FEATURE_NAMES = [
    "Time",
    *[f"V{i}" for i in range(1, 29)],
    "Amount",
]


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def calculate_sha256(file_path):
    """Calculate the SHA256 hash of a file."""

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def create_demo_transaction():
    """Create a valid synthetic transaction."""

    return {
        "transaction_id": "AUTOMATED-DEMO-001",
        "Time": 3600.0,
        **{f"V{i}": 0.0 for i in range(1, 29)},
        "Amount": 150.0,
    }


def get_json(response, expected_status=200):
    """Verify HTTP status and return JSON."""

    assert response.status_code == expected_status, (
        f"Expected HTTP {expected_status}, "
        f"received {response.status_code}: "
        f"{response.text}"
    )

    return response.json()


# ============================================================
# PYTEST FIXTURES
# ============================================================

@pytest.fixture(scope="session")
def official_evaluation():

    with open(EVALUATION_PATH, encoding="utf-8") as file:
        return json.load(file)


@pytest.fixture(scope="session")
def client(official_evaluation):
    """
    Initialize FastAPI once for the entire test session.
    Verify model integrity before and after testing.
    """

    original_hash = calculate_sha256(MODEL_BUNDLE_PATH)

    assert original_hash == (
        official_evaluation["model_bundle_sha256"]
    )

    with TestClient(app) as test_client:
        yield test_client

    final_hash = calculate_sha256(MODEL_BUNDLE_PATH)

    assert final_hash == original_hash, (
        "Model artifact changed during testing."
    )


@pytest.fixture
def demo_transaction():

    return create_demo_transaction()


@pytest.fixture(scope="session")
def real_cases(client):
    """
    Recover four historical test transactions.

    Time and Amount are inverse-transformed because
    the API expects original, unscaled inputs.
    """

    model_service = app.state.model_service

    X_test = pd.read_csv(TEST_FEATURES_PATH)

    predictions = pd.read_csv(TEST_PREDICTIONS_PATH)

    assert len(X_test) == len(predictions)

    selected_indices = {
        "true_positive": 37309,
        "true_negative": 520,
        "false_positive": 37236,
        "false_negative": 0,
    }

    cases = {}

    for case_name, index in selected_indices.items():

        row = X_test.iloc[[index]].copy()

        scaled_columns = ["Time", "Amount"]

        scaled_values = row[scaled_columns].to_numpy()

        original_values = (
            model_service.scaler.inverse_transform(
                scaled_values
            )
        )

        row[scaled_columns] = original_values

        transaction = {
            "transaction_id": f"TEST-ROW-{index}"
        }

        for feature in FEATURE_NAMES:

            value = float(row.iloc[0][feature])

            if feature in scaled_columns:

                if -1e-9 <= value < 0:
                    value = 0.0

            transaction[feature] = value

        official = predictions.iloc[index]

        assert int(official["Transaction_Index"]) == index

        cases[case_name] = {
            "transaction": transaction,
            "actual_class": int(
                official["Actual_Class"]
            ),
            "prediction": int(
                official["Predicted_Class"]
            ),
            "fraud_score": float(
                official["Fraud_Score"]
            ),
        }

    return cases


# ============================================================
# SECTION 1: SYSTEM TESTING
# ============================================================

def test_welcome_endpoint(client):

    data = get_json(client.get("/"))

    assert data["project_name"] == "FraudLens-AI"
    assert data["api_version"] == "1.0.0"
    assert data["documentation_url"] == "/docs"
    assert data["health_check_url"] == "/health"


def test_health_endpoint(client):

    data = get_json(client.get("/health"))

    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert data["scaler_loaded"] is True
    assert data["shap_ready"] is True
    assert data["analytics_ready"] is True
    assert data["model_version"] == "1.0.0"


def test_swagger_documentation(client):

    response = client.get("/docs")

    assert response.status_code == 200
    assert "Swagger UI" in response.text


def test_openapi_schema(client):

    data = get_json(client.get("/openapi.json"))

    expected_paths = {
        "/",
        "/health",
        "/model/info",
        "/model/metrics",
        "/predict",
        "/predict/batch",
        "/explain",
        "/analytics/summary",
        "/analytics/features",
    }

    assert expected_paths.issubset(data["paths"])


# ============================================================
# SECTION 2: MODEL TESTING
# ============================================================

def test_model_information(client, official_evaluation):

    data = get_json(client.get("/model/info"))

    assert data["model_name"] == "Random Forest"
    assert data["model_version"] == "1.0.0"
    assert data["number_of_features"] == 30
    assert data["feature_names"] == FEATURE_NAMES
    assert data["scaled_columns"] == ["Time", "Amount"]
    assert data["score_calibrated"] is False

    assert data["decision_threshold"] == (
        EXPECTED_THRESHOLD
    )

    assert data["score_tolerance"] == EXPECTED_TOLERANCE

    assert data["effective_threshold"] == (
        EXPECTED_THRESHOLD - EXPECTED_TOLERANCE
    )

    assert data["model_bundle_sha256"] == (
        official_evaluation["model_bundle_sha256"]
    )


def test_official_model_metrics(
    client,
    official_evaluation,
):

    data = get_json(client.get("/model/metrics"))

    expected = official_evaluation["test_metrics"]

    metric_names = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "f2_score",
        "roc_auc",
        "average_precision",
        "specificity",
        "balanced_accuracy",
        "false_positive_rate",
        "false_negative_rate",
        "alert_rate",
    ]

    for metric in metric_names:

        assert data[metric] == pytest.approx(
            expected[metric],
            abs=1e-12,
            rel=0,
        )

    assert data["evaluation_dataset"] == "Held-out test"
    assert data["test_samples"] == 42559


def test_confusion_matrix_counts(client):

    data = get_json(client.get("/model/metrics"))

    assert data["true_negatives"] == 42476
    assert data["false_positives"] == 12
    assert data["false_negatives"] == 15
    assert data["true_positives"] == 56

    total = (
        data["true_negatives"]
        + data["false_positives"]
        + data["false_negatives"]
        + data["true_positives"]
    )

    assert total == data["test_samples"]


# ============================================================
# SECTION 3: SINGLE PREDICTION TESTING
# ============================================================

def test_demo_transaction(client, demo_transaction):

    data = get_json(
        client.post("/predict", json=demo_transaction)
    )

    assert data["prediction"] == 0
    assert data["prediction_label"] == "Legitimate"
    assert data["risk_level"] == "Low"
    assert data["score_calibrated"] is False

    assert data["fraud_score"] == pytest.approx(
        0.00006618261909910176,
        abs=1e-12,
        rel=0,
    )

    assert data["processing_time_ms"] >= 0


@pytest.mark.parametrize(
    "case_name,actual_class,expected_prediction",
    [
        ("true_positive", 1, 1),
        ("true_negative", 0, 0),
        ("false_positive", 0, 1),
        ("false_negative", 1, 0),
    ],
)
def test_historical_predictions(
    client,
    real_cases,
    case_name,
    actual_class,
    expected_prediction,
):

    case = real_cases[case_name]

    data = get_json(
        client.post(
            "/predict",
            json=case["transaction"],
        )
    )

    assert case["actual_class"] == actual_class

    assert case["prediction"] == expected_prediction

    assert data["prediction"] == expected_prediction

    assert data["fraud_score"] == pytest.approx(
        case["fraud_score"],
        abs=1e-12,
        rel=0,
    )

    expected_label = (
        "Fraud"
        if expected_prediction == 1
        else "Legitimate"
    )

    assert data["prediction_label"] == expected_label

    assert data["transaction_id"] == (
        case["transaction"]["transaction_id"]
    )


def test_prediction_repeatability(
    client,
    demo_transaction,
):

    first = get_json(
        client.post("/predict", json=demo_transaction)
    )

    second = get_json(
        client.post("/predict", json=demo_transaction)
    )

    assert first["prediction"] == second["prediction"]

    assert first["fraud_score"] == pytest.approx(
        second["fraud_score"],
        abs=1e-12,
        rel=0,
    )


def test_decision_threshold_boundary(client):

    service = app.state.model_service

    threshold = service.effective_threshold

    scores = np.array([
        np.nextafter(threshold, -np.inf),
        threshold,
        np.nextafter(threshold, np.inf),
    ])

    predictions = service.classify_scores(scores)

    assert predictions.tolist() == [0, 1, 1]


# ============================================================
# SECTION 4: BATCH PREDICTION TESTING
# ============================================================

def test_mixed_batch_prediction(client, real_cases):

    transactions = [
        real_cases["true_negative"]["transaction"],
        real_cases["true_positive"]["transaction"],
    ]

    data = get_json(
        client.post(
            "/predict/batch",
            json={"transactions": transactions},
        )
    )

    assert data["total_transactions"] == 2
    assert data["legitimate_transactions"] == 1
    assert data["fraudulent_transactions"] == 1
    assert data["fraud_flag_rate"] == 0.5

    assert len(data["predictions"]) == 2

    assert data["predictions"][0]["prediction"] == 0
    assert data["predictions"][1]["prediction"] == 1

    assert data["total_processing_time_ms"] >= 0


def test_batch_single_consistency(client, real_cases):

    transactions = [
        case["transaction"]
        for case in real_cases.values()
    ]

    batch = get_json(
        client.post(
            "/predict/batch",
            json={"transactions": transactions},
        )
    )

    assert batch["total_transactions"] == 4

    for transaction, batch_result in zip(
        transactions,
        batch["predictions"],
    ):

        single = get_json(
            client.post("/predict", json=transaction)
        )

        assert batch_result["prediction"] == (
            single["prediction"]
        )

        assert batch_result["transaction_id"] == (
            single["transaction_id"]
        )

        assert batch_result["fraud_score"] == (
            pytest.approx(
                single["fraud_score"],
                abs=1e-12,
                rel=0,
            )
        )


def test_maximum_batch_size(client, demo_transaction):

    transactions = [
        {
            **demo_transaction,
            "transaction_id": f"BATCH-{i}",
        }
        for i in range(1000)
    ]

    data = get_json(
        client.post(
            "/predict/batch",
            json={"transactions": transactions},
        )
    )

    assert data["total_transactions"] == 1000
    assert len(data["predictions"]) == 1000

    assert (
        data["legitimate_transactions"]
        + data["fraudulent_transactions"]
    ) == 1000


# ============================================================
# SECTION 5: EXPLAINABLE AI TESTING
# ============================================================

@pytest.mark.parametrize(
    "case_name",
    [
        "true_positive",
        "true_negative",
        "false_positive",
        "false_negative",
    ],
)
def test_shap_explanation(
    client,
    real_cases,
    case_name,
):

    case = real_cases[case_name]

    data = get_json(
        client.post(
            "/explain",
            json={
                "transaction": case["transaction"],
                "top_n": 10,
            },
        )
    )

    assert data["explainer_type"] == "TreeExplainer"
    assert data["explained_class"] == 1
    assert data["additivity_verified"] is True
    assert data["additivity_error"] <= 1e-6

    assert data["prediction"]["prediction"] == (
        case["prediction"]
    )

    assert data["prediction"]["fraud_score"] == (
        pytest.approx(
            case["fraud_score"],
            abs=1e-12,
            rel=0,
        )
    )

    reconstructed = (
        data["base_value"]
        + data["total_shap_contribution"]
    )

    assert reconstructed == pytest.approx(
        data["prediction"]["fraud_score"],
        abs=1e-6,
        rel=0,
    )

    assert data["reconstructed_score"] == pytest.approx(
        reconstructed,
        abs=1e-6,
        rel=0,
    )

    assert len(data["top_features"]) == 10

    importance = [
        feature["absolute_shap_value"]
        for feature in data["top_features"]
    ]

    assert importance == sorted(
        importance,
        reverse=True,
    )


def test_all_shap_features(client, demo_transaction):

    data = get_json(
        client.post(
            "/explain",
            json={
                "transaction": demo_transaction,
                "top_n": 30,
            },
        )
    )

    features = data["top_features"]

    assert len(features) == 30

    assert {f["feature"] for f in features} == (
        set(FEATURE_NAMES)
    )

    total = sum(f["shap_value"] for f in features)

    assert total == pytest.approx(
        data["total_shap_contribution"],
        abs=1e-6,
        rel=0,
    )

    for feature in features:

        value = feature["shap_value"]

        if value > 0:
            expected = "Increases Fraud Score"

        elif value < 0:
            expected = "Decreases Fraud Score"

        else:
            expected = "No Contribution"

        assert feature["direction"] == expected


def test_minimum_shap_features(
    client,
    demo_transaction,
):

    data = get_json(
        client.post(
            "/explain",
            json={
                "transaction": demo_transaction,
                "top_n": 1,
            },
        )
    )

    assert len(data["top_features"]) == 1
    assert data["additivity_verified"] is True


# ============================================================
# SECTION 6: ANALYTICS TESTING
# ============================================================

def test_analytics_summary(client):

    data = get_json(
        client.get("/analytics/summary")
    )

    assert data["total_test_transactions"] == 42559
    assert data["actual_legitimate_transactions"] == 42488
    assert data["actual_fraud_transactions"] == 71
    assert data["detected_fraud_transactions"] == 56
    assert data["missed_fraud_transactions"] == 15
    assert data["false_alerts"] == 12


def test_financial_analytics(client):

    data = get_json(
        client.get("/analytics/summary")
    )

    assert data["total_fraud_amount"] == pytest.approx(
        9240.67
    )

    assert data["detected_fraud_amount"] == pytest.approx(
        6001.87
    )

    assert data["missed_fraud_amount"] == pytest.approx(
        3238.80
    )

    assert data["false_alert_amount"] == pytest.approx(
        1555.18
    )

    total = (
        data["detected_fraud_amount"]
        + data["missed_fraud_amount"]
    )

    assert total == pytest.approx(
        data["total_fraud_amount"]
    )

    expected_rate = 6001.87 / 9240.67

    assert data["fraud_amount_detection_rate"] == (
        pytest.approx(expected_rate)
    )


def test_analytics_metrics_consistency(client):

    analytics = get_json(
        client.get("/analytics/summary")
    )

    metrics = get_json(
        client.get("/model/metrics")
    )

    for metric in [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "average_precision",
        "decision_threshold",
    ]:

        assert analytics[metric] == metrics[metric]


@pytest.mark.parametrize("top_n", [1, 10, 15, 30])
def test_global_feature_importance(client, top_n):

    data = get_json(
        client.get(
            "/analytics/features",
            params={"top_n": top_n},
        )
    )

    assert data["model_name"] == "Random Forest"
    assert data["explainer_type"] == "TreeExplainer"
    assert data["sample_source"] == "Validation"
    assert data["sample_size"] == 1000

    features = data["features"]

    assert len(features) == top_n

    assert features[0]["feature"] == "V14"

    ranks = [feature["rank"] for feature in features]

    assert ranks == list(range(1, top_n + 1))

    importance = [
        feature["mean_absolute_shap"]
        for feature in features
    ]

    assert importance == sorted(
        importance,
        reverse=True,
    )

    if top_n == 30:

        total_importance = sum(
            feature["relative_importance_percent"]
            for feature in features
        )

        assert total_importance == pytest.approx(
            100.0,
            abs=1e-6,
        )


# ============================================================
# SECTION 7: INVALID INPUT TESTING
# ============================================================

def test_missing_feature(client, demo_transaction):

    del demo_transaction["V14"]

    response = client.post(
        "/predict",
        json=demo_transaction,
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "feature,value",
    [
        ("Amount", -100.0),
        ("Time", -1.0),
        ("V1", "invalid"),
        ("V2", None),
        ("Amount", "150.0"),
        ("V3", True),
    ],
)
def test_invalid_feature_values(
    client,
    demo_transaction,
    feature,
    value,
):

    demo_transaction[feature] = value

    response = client.post(
        "/predict",
        json=demo_transaction,
    )

    assert response.status_code == 422


def test_unexpected_feature(client, demo_transaction):

    demo_transaction["unknown_feature"] = 123

    response = client.post(
        "/predict",
        json=demo_transaction,
    )

    assert response.status_code == 422


def test_empty_transaction(client):

    response = client.post("/predict", json={})

    assert response.status_code == 422


def test_empty_batch(client):

    response = client.post(
        "/predict/batch",
        json={"transactions": []},
    )

    assert response.status_code == 422


def test_oversized_batch(client, demo_transaction):

    transactions = [
        demo_transaction.copy()
        for _ in range(1001)
    ]

    response = client.post(
        "/predict/batch",
        json={"transactions": transactions},
    )

    assert response.status_code == 422


@pytest.mark.parametrize("top_n", [0, 31, -1])
def test_invalid_explanation_limit(
    client,
    demo_transaction,
    top_n,
):

    response = client.post(
        "/explain",
        json={
            "transaction": demo_transaction,
            "top_n": top_n,
        },
    )

    assert response.status_code == 422


@pytest.mark.parametrize("top_n", [0, 31, -1, "abc"])
def test_invalid_global_feature_limit(client, top_n):

    response = client.get(
        "/analytics/features",
        params={"top_n": top_n},
    )

    assert response.status_code == 422


def test_unknown_endpoint(client):

    response = client.get("/unknown-endpoint")

    assert response.status_code == 404


def test_invalid_http_method(client):

    response = client.get("/predict")

    assert response.status_code == 405


# ============================================================
# SECTION 8: MODEL INTEGRITY TESTING
# ============================================================

def test_model_artifact_integrity(
    client,
    official_evaluation,
):

    current_hash = calculate_sha256(MODEL_BUNDLE_PATH)

    assert current_hash == (
        official_evaluation["model_bundle_sha256"]
    )


def test_locked_model_configuration(client):

    data = get_json(client.get("/model/info"))

    assert data["decision_threshold"] == (
        EXPECTED_THRESHOLD
    )

    assert data["score_tolerance"] == (
        EXPECTED_TOLERANCE
    )

    assert data["model_version"] == "1.0.0"

    assert app.state.model_service.model.n_jobs == 1


# ============================================================
# END OF AUTOMATED API INTEGRATION TESTS
# ============================================================