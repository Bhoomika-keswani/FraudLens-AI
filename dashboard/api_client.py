
"""
FraudLens-AI
Dashboard API Communication Client

Provides communication between the Streamlit
frontend and FastAPI backend.

Responsibilities:
- HTTP requests
- JSON response handling
- Connection management
- Timeout handling
- API error handling
- Transaction predictions
- Batch predictions
- SHAP explanations
- Model performance metrics
- Financial analytics
- Global feature importance
"""

import math
from typing import Any

import requests

from dashboard.config import (
    API_BASE_URL,
    API_ENDPOINTS,
    API_TIMEOUT,
    BATCH_API_TIMEOUT,
    EXPLANATION_API_TIMEOUT,
    HEALTH_CHECK_TIMEOUT,
    FEATURE_NAMES,
    MAX_BATCH_SIZE,
    DEFAULT_SHAP_TOP_N,
    DEFAULT_GLOBAL_TOP_N,
    MIN_SHAP_FEATURES,
    MAX_SHAP_FEATURES,
)


# ============================================================
# 1. CUSTOM API EXCEPTIONS
# ============================================================

class APIClientError(Exception):
    """Base exception for dashboard API errors."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        details: Any = None,
    ):
        super().__init__(message)

        self.message = message
        self.status_code = status_code
        self.details = details


class APIConnectionError(APIClientError):
    """Raised when the backend cannot be reached."""

    pass


class APITimeoutError(APIClientError):
    """Raised when an API request times out."""

    pass


class APIValidationError(APIClientError):
    """Raised when request validation fails."""

    pass


class APIResponseError(APIClientError):
    """Raised when the API returns an invalid response."""

    pass


# ============================================================
# 2. API CLIENT CLASS
# ============================================================

class FraudLensAPIClient:
    """Reusable HTTP client for the FraudLens-AI backend."""

    def __init__(
        self,
        base_url: str = API_BASE_URL,
    ):

        self.base_url = base_url.rstrip("/")

        if not self.base_url.startswith(
            ("http://", "https://")
        ):
            raise ValueError("Invalid API base URL.")

        self.session = requests.Session()

        self.session.headers.update(
            {
                "Accept": "application/json",
                "Content-Type": "application/json",
            }
        )


    # ========================================================
    # 3. CONNECTION MANAGEMENT
    # ========================================================

    def close(self):
        """Close the HTTP session."""

        self.session.close()


    def __enter__(self):
        """Support context manager usage."""

        return self


    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):
        """Release session resources."""

        self.close()


    # ========================================================
    # 4. BUILD API URL
    # ========================================================

    def build_url(
        self,
        endpoint_name: str,
    ) -> str:

        if endpoint_name not in API_ENDPOINTS:

            raise APIClientError(
                f"Unknown API endpoint: {endpoint_name}"
            )

        endpoint = API_ENDPOINTS[endpoint_name]

        return f"{self.base_url}{endpoint}"


    # ========================================================
    # 5. EXTRACT API ERROR DETAILS
    # ========================================================

    @staticmethod
    def extract_error_details(response):

        try:

            data = response.json()

            if isinstance(data, dict):
                return data.get("detail", data)

            return data

        except ValueError:

            return "The server returned a non-JSON error."


    # ========================================================
    # 6. FORMAT VALIDATION ERRORS
    # ========================================================

    @staticmethod
    def format_validation_error(details):

        if isinstance(details, list):

            messages = []

            for item in details:

                if not isinstance(item, dict):
                    continue

                location = " -> ".join(
                    str(part)
                    for part in item.get("loc", [])
                )

                message = item.get(
                    "msg",
                    "Invalid input.",
                )

                messages.append(
                    f"{location}: {message}"
                )

            if messages:
                return "; ".join(messages)

        if isinstance(details, str):
            return details

        return "Request validation failed."


    # ========================================================
    # 7. CENTRAL HTTP REQUEST METHOD
    # ========================================================

    def _request(
        self,
        method: str,
        endpoint_name: str,
        payload: dict | None = None,
        params: dict | None = None,
        timeout: int = API_TIMEOUT,
    ) -> dict:

        url = self.build_url(endpoint_name)

        try:

            response = self.session.request(
                method=method,
                url=url,
                json=payload,
                params=params,
                timeout=timeout,
                allow_redirects=False,
            )

        except requests.exceptions.Timeout as error:

            raise APITimeoutError(
                f"API request timed out after "
                f"{timeout} seconds."
            ) from error

        except requests.exceptions.ConnectionError as error:

            raise APIConnectionError(
                "Unable to connect to FraudLens-AI API. "
                "Make sure the FastAPI server is running."
            ) from error

        except requests.exceptions.RequestException as error:

            raise APIClientError(
                "An HTTP request error occurred."
            ) from error

        status_code = response.status_code

        # Handle validation errors

        if status_code in (400, 422):

            details = self.extract_error_details(
                response
            )

            message = self.format_validation_error(
                details
            )

            raise APIValidationError(
                message=message,
                status_code=status_code,
                details=details,
            )

        # Handle missing endpoints

        if status_code == 404:

            raise APIResponseError(
                message="API endpoint was not found.",
                status_code=status_code,
            )

        # Handle unavailable services

        if status_code == 503:

            raise APIResponseError(
                message=(
                    "The backend service is temporarily "
                    "unavailable."
                ),
                status_code=status_code,
            )

        # Handle internal server errors

        if status_code >= 500:

            raise APIResponseError(
                message=(
                    "The backend encountered an "
                    "internal server error."
                ),
                status_code=status_code,
            )

        # Handle other unexpected HTTP responses

        if not 200 <= status_code < 300:

            raise APIResponseError(
                message=(
                    f"Unexpected HTTP status: "
                    f"{status_code}"
                ),
                status_code=status_code,
            )

        # Parse successful JSON response

        try:

            data = response.json()

        except ValueError as error:

            raise APIResponseError(
                message="Invalid JSON response from API.",
                status_code=status_code,
            ) from error

        if not isinstance(data, dict):

            raise APIResponseError(
                message="Unexpected API response format.",
                status_code=status_code,
            )

        return data


    # ========================================================
    # 8. TRANSACTION VALIDATION
    # ========================================================

    @staticmethod
    def validate_transaction(
        transaction: dict,
    ) -> dict:

        if not isinstance(transaction, dict):

            raise APIValidationError(
                "Transaction must be a dictionary."
            )

        missing_features = [
            feature
            for feature in FEATURE_NAMES
            if feature not in transaction
        ]

        if missing_features:

            raise APIValidationError(
                "Missing transaction features: "
                + ", ".join(missing_features)
            )

        allowed_fields = set(
            FEATURE_NAMES + ["transaction_id"]
        )

        unexpected_fields = (
            set(transaction) - allowed_fields
        )

        if unexpected_fields:

            raise APIValidationError(
                "Unexpected transaction fields: "
                + ", ".join(
                    sorted(map(str, unexpected_fields))
                )
            )

        validated = {}

        transaction_id = transaction.get(
            "transaction_id"
        )

        if transaction_id is not None:

            if (
                not isinstance(transaction_id, str)
                or not 1 <= len(transaction_id) <= 100
            ):

                raise APIValidationError(
                    "Transaction ID must contain "
                    "1 to 100 characters."
                )

            validated["transaction_id"] = transaction_id

        for feature in FEATURE_NAMES:

            value = transaction[feature]

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
            ):

                raise APIValidationError(
                    f"{feature} must be numeric."
                )

            try:

                value = float(value)

            except (ValueError, OverflowError) as error:

                raise APIValidationError(
                    f"Invalid value for {feature}."
                ) from error

            if not math.isfinite(value):

                raise APIValidationError(
                    f"{feature} must be a finite number."
                )

            if (
                feature in ("Time", "Amount")
                and value < 0
            ):

                raise APIValidationError(
                    f"{feature} cannot be negative."
                )

            validated[feature] = value

        return validated


    # ========================================================
    # 9. SHAP FEATURE LIMIT VALIDATION
    # ========================================================

    @staticmethod
    def validate_top_n(top_n: int):

        if (
            isinstance(top_n, bool)
            or not isinstance(top_n, int)
            or not (
                MIN_SHAP_FEATURES
                <= top_n
                <= MAX_SHAP_FEATURES
            )
        ):

            raise APIValidationError(
                "Feature count must be an integer "
                "between 1 and 30."
            )


    # ========================================================
    # 10. WELCOME ENDPOINT
    # ========================================================

    def get_welcome(self) -> dict:

        return self._request(
            method="GET",
            endpoint_name="welcome",
        )


    # ========================================================
    # 11. HEALTH CHECK ENDPOINT
    # ========================================================

    def get_health(self) -> dict:

        return self._request(
            method="GET",
            endpoint_name="health",
            timeout=HEALTH_CHECK_TIMEOUT,
        )


    def is_backend_healthy(self) -> bool:

        try:

            health = self.get_health()

            return (
                health.get("status") == "healthy"
                and health.get("project_name")
                == "FraudLens-AI"
                and health.get("model_loaded") is True
                and health.get("scaler_loaded") is True
                and health.get("shap_ready") is True
                and health.get("analytics_ready") is True
            )

        except APIClientError:

            return False


    # ========================================================
    # 12. MODEL INFORMATION
    # ========================================================

    def get_model_info(self) -> dict:

        return self._request(
            method="GET",
            endpoint_name="model_info",
        )


    # ========================================================
    # 13. MODEL PERFORMANCE METRICS
    # ========================================================

    def get_model_metrics(self) -> dict:

        return self._request(
            method="GET",
            endpoint_name="model_metrics",
        )


    # ========================================================
    # 14. SINGLE TRANSACTION PREDICTION
    # ========================================================

    def predict(
        self,
        transaction: dict,
    ) -> dict:

        validated = self.validate_transaction(
            transaction
        )

        return self._request(
            method="POST",
            endpoint_name="predict",
            payload=validated,
        )


    # ========================================================
    # 15. BATCH TRANSACTION PREDICTION
    # ========================================================

    def predict_batch(
        self,
        transactions: list[dict],
    ) -> dict:

        if not isinstance(transactions, list):

            raise APIValidationError(
                "Transactions must be provided as a list."
            )

        if not transactions:

            raise APIValidationError(
                "Transaction batch cannot be empty."
            )

        if len(transactions) > MAX_BATCH_SIZE:

            raise APIValidationError(
                f"Maximum batch size is "
                f"{MAX_BATCH_SIZE} transactions."
            )

        validated_transactions = []

        for index, transaction in enumerate(
            transactions
        ):

            try:

                validated_transactions.append(
                    self.validate_transaction(
                        transaction
                    )
                )

            except APIValidationError as error:

                raise APIValidationError(
                    f"Transaction {index + 1}: "
                    f"{error.message}"
                ) from error

        payload = {
            "transactions": validated_transactions
        }

        return self._request(
            method="POST",
            endpoint_name="batch_predict",
            payload=payload,
            timeout=BATCH_API_TIMEOUT,
        )


    # ========================================================
    # 16. SHAP TRANSACTION EXPLANATION
    # ========================================================

    def explain(
        self,
        transaction: dict,
        top_n: int = DEFAULT_SHAP_TOP_N,
    ) -> dict:

        validated = self.validate_transaction(
            transaction
        )

        self.validate_top_n(top_n)

        payload = {
            "transaction": validated,
            "top_n": top_n,
        }

        return self._request(
            method="POST",
            endpoint_name="explain",
            payload=payload,
            timeout=EXPLANATION_API_TIMEOUT,
        )


    # ========================================================
    # 17. FINANCIAL ANALYTICS
    # ========================================================

    def get_analytics_summary(self) -> dict:

        return self._request(
            method="GET",
            endpoint_name="analytics_summary",
        )


    # ========================================================
    # 18. GLOBAL FEATURE IMPORTANCE
    # ========================================================

    def get_global_features(
        self,
        top_n: int = DEFAULT_GLOBAL_TOP_N,
    ) -> dict:

        self.validate_top_n(top_n)

        return self._request(
            method="GET",
            endpoint_name="global_features",
            params={"top_n": top_n},
        )


# ============================================================
# 19. CREATE SYNTHETIC DEMO TRANSACTION
# ============================================================

def create_demo_transaction() -> dict:
    """Create a synthetic transaction for client testing."""

    transaction = {
        "transaction_id": "DASHBOARD-DEMO-001",
        "Time": 3600.0,
    }

    for index in range(1, 29):

        transaction[f"V{index}"] = 0.0

    transaction["Amount"] = 150.0

    return transaction


# ============================================================
# 20. API CLIENT INTEGRATION TESTS
# ============================================================

def run_api_client_tests():

    print("=" * 65)
    print("FRAUDLENS-AI DASHBOARD API CLIENT TESTS")
    print("=" * 65)

    passed_tests = 0

    with FraudLensAPIClient() as client:

        print(f"\nAPI base URL: {client.base_url}")

        # ----------------------------------------------------
        # TEST 1: Welcome endpoint
        # ----------------------------------------------------

        print("\nTEST 1: Welcome endpoint")

        welcome = client.get_welcome()

        assert welcome["project_name"] == "FraudLens-AI"

        print("Project:", welcome["project_name"])
        print("API version:", welcome["api_version"])
        print("TEST 1: PASSED")

        passed_tests += 1

        # ----------------------------------------------------
        # TEST 2: Backend health
        # ----------------------------------------------------

        print("\nTEST 2: Backend health")

        health = client.get_health()

        assert health["status"] == "healthy"
        assert client.is_backend_healthy()

        print("Backend status:", health["status"])
        print("Model loaded:", health["model_loaded"])
        print("SHAP ready:", health["shap_ready"])
        print("Analytics ready:", health["analytics_ready"])
        print("TEST 2: PASSED")

        passed_tests += 1

        # ----------------------------------------------------
        # TEST 3: Model information
        # ----------------------------------------------------

        print("\nTEST 3: Model information")

        model_info = client.get_model_info()

        assert model_info["number_of_features"] == 30

        assert (
            model_info["feature_names"]
            == FEATURE_NAMES
        )

        assert model_info["score_calibrated"] is False

        print("Model:", model_info["model_name"])
        print("Version:", model_info["model_version"])
        print(
            "Threshold:",
            model_info["decision_threshold"],
        )
        print("TEST 3: PASSED")

        passed_tests += 1

        # ----------------------------------------------------
        # TEST 4: Official model metrics
        # ----------------------------------------------------

        print("\nTEST 4: Official model metrics")

        metrics = client.get_model_metrics()

        assert metrics["test_samples"] > 0

        assert (
            metrics["evaluation_dataset"]
            == "Held-out test"
        )

        assert (
            metrics["true_positives"]
            + metrics["true_negatives"]
            + metrics["false_positives"]
            + metrics["false_negatives"]
            == metrics["test_samples"]
        )

        print(
            f"Accuracy: "
            f"{metrics['accuracy']:.4%}"
        )

        print(
            f"Precision: "
            f"{metrics['precision']:.2%}"
        )

        print(
            f"Recall: "
            f"{metrics['recall']:.2%}"
        )

        print(
            f"F1 score: "
            f"{metrics['f1_score']:.2%}"
        )

        print("TEST 4: PASSED")

        passed_tests += 1

        # ----------------------------------------------------
        # TEST 5: Single prediction
        # ----------------------------------------------------

        print("\nTEST 5: Single transaction prediction")

        transaction = create_demo_transaction()

        prediction = client.predict(transaction)

        assert prediction["prediction"] in (0, 1)

        assert 0 <= prediction["fraud_score"] <= 1

        assert (
            prediction["transaction_id"]
            == transaction["transaction_id"]
        )

        expected_class = int(
            prediction["fraud_score"]
            >= model_info["effective_threshold"]
        )

        assert (
            prediction["prediction"]
            == expected_class
        )

        print(
            "Prediction:",
            prediction["prediction_label"],
        )

        print(
            "Fraud score:",
            prediction["fraud_score"],
        )

        print(
            "Risk level:",
            prediction["risk_level"],
        )

        print("TEST 5: PASSED")

        passed_tests += 1

        # ----------------------------------------------------
        # TEST 6: Batch prediction
        # ----------------------------------------------------

        print("\nTEST 6: Batch prediction")

        second_transaction = transaction.copy()

        second_transaction["transaction_id"] = (
            "DASHBOARD-DEMO-002"
        )

        second_transaction["Amount"] = 500.0

        batch = client.predict_batch(
            [
                transaction,
                second_transaction,
            ]
        )

        assert batch["total_transactions"] == 2

        assert len(batch["predictions"]) == 2

        assert (
            batch["legitimate_transactions"]
            + batch["fraudulent_transactions"]
            == 2
        )

        assert (
            batch["predictions"][0]["prediction"]
            == prediction["prediction"]
        )

        assert math.isclose(
            batch["predictions"][0]["fraud_score"],
            prediction["fraud_score"],
            abs_tol=1e-12,
            rel_tol=0,
        )

        print(
            "Total transactions:",
            batch["total_transactions"],
        )

        print(
            "Legitimate:",
            batch["legitimate_transactions"],
        )

        print(
            "Fraud:",
            batch["fraudulent_transactions"],
        )

        print("TEST 6: PASSED")

        passed_tests += 1

        # ----------------------------------------------------
        # TEST 7: SHAP explanation
        # ----------------------------------------------------

        print("\nTEST 7: SHAP explanation")

        explanation = client.explain(
            transaction,
            top_n=10,
        )

        assert explanation["additivity_verified"]

        assert len(
            explanation["top_features"]
        ) == 10

        assert math.isclose(
            explanation["reconstructed_score"],
            prediction["fraud_score"],
            abs_tol=1e-6,
            rel_tol=0,
        )

        print(
            "Explainer:",
            explanation["explainer_type"],
        )

        print(
            "Additivity verified:",
            explanation["additivity_verified"],
        )

        print(
            "Explanation features:",
            len(explanation["top_features"]),
        )

        print("TEST 7: PASSED")

        passed_tests += 1

        # ----------------------------------------------------
        # TEST 8: Financial analytics
        # ----------------------------------------------------

        print("\nTEST 8: Financial analytics")

        analytics = client.get_analytics_summary()

        assert (
            analytics["total_test_transactions"]
            == metrics["test_samples"]
        )

        assert (
            analytics["detected_fraud_transactions"]
            == metrics["true_positives"]
        )

        assert math.isclose(
            analytics["total_fraud_amount"],
            analytics["detected_fraud_amount"]
            + analytics["missed_fraud_amount"],
            abs_tol=0.01,
            rel_tol=0,
        )

        print(
            "Total test transactions:",
            analytics["total_test_transactions"],
        )

        print(
            "Detected fraud:",
            analytics["detected_fraud_transactions"],
        )

        print(
            "Missed fraud:",
            analytics["missed_fraud_transactions"],
        )

        print(
            "Fraud amount detection rate:",
            f"{analytics['fraud_amount_detection_rate']:.2%}",
        )

        print("TEST 8: PASSED")

        passed_tests += 1

        # ----------------------------------------------------
        # TEST 9: Global feature importance
        # ----------------------------------------------------

        print("\nTEST 9: Global feature importance")

        global_features = client.get_global_features(
            top_n=15
        )

        assert len(
            global_features["features"]
        ) == 15

        assert global_features["sample_size"] > 0

        print(
            "Sample source:",
            global_features["sample_source"],
        )

        print(
            "Sample size:",
            global_features["sample_size"],
        )

        print(
            "Most influential feature:",
            global_features["features"][0]["feature"],
        )

        print("TEST 9: PASSED")

        passed_tests += 1

        # ----------------------------------------------------
        # TEST 10: Invalid transaction handling
        # ----------------------------------------------------

        print("\nTEST 10: Invalid transaction handling")

        invalid_transaction = transaction.copy()

        invalid_transaction["Amount"] = -100.0

        try:

            client.predict(invalid_transaction)

        except APIValidationError as error:

            print(
                "Invalid input correctly rejected:",
                error.message,
            )

        else:

            raise AssertionError(
                "Negative amount was not rejected."
            )

        print("TEST 10: PASSED")

        passed_tests += 1

        # ----------------------------------------------------
        # TEST 11: Empty batch handling
        # ----------------------------------------------------

        print("\nTEST 11: Empty batch handling")

        try:

            client.predict_batch([])

        except APIValidationError as error:

            print(
                "Empty batch correctly rejected:",
                error.message,
            )

        else:

            raise AssertionError(
                "Empty batch was not rejected."
            )

        print("TEST 11: PASSED")

        passed_tests += 1

        # ----------------------------------------------------
        # TEST 12: Invalid SHAP limit handling
        # ----------------------------------------------------

        print("\nTEST 12: Invalid SHAP limit handling")

        try:

            client.get_global_features(top_n=31)

        except APIValidationError as error:

            print(
                "Invalid limit correctly rejected:",
                error.message,
            )

        else:

            raise AssertionError(
                "Invalid SHAP limit was not rejected."
            )

        print("TEST 12: PASSED")

        passed_tests += 1

        # ----------------------------------------------------
        # TEST 13: Backend HTTP error handling
        # ----------------------------------------------------

        print("\nTEST 13: Backend HTTP error handling")

        try:

            client._request(
                method="POST",
                endpoint_name="predict",
                payload={},
            )

        except APIValidationError as error:

            assert error.status_code == 422

            print(
                "Backend validation error handled:",
                error.status_code,
            )

        else:

            raise AssertionError(
                "Backend validation error was not handled."
            )

        print("TEST 13: PASSED")

        passed_tests += 1

    # ========================================================
    # FINAL TEST SUMMARY
    # ========================================================

    print("\n" + "=" * 65)
    print("API CLIENT TEST SUMMARY")
    print("=" * 65)

    print(f"Tests passed: {passed_tests}/13")
    print("Backend connectivity: VERIFIED")
    print("API endpoints tested: 9/9")
    print("Single prediction: READY")
    print("Batch prediction: READY")
    print("SHAP explanation: READY")
    print("Financial analytics: READY")
    print("Global feature importance: READY")
    print("Input validation: VERIFIED")
    print("HTTP 422 error handling: VERIFIED")
    print("Model retrained: NO")
    print("Threshold changed: NO")

    print("\nDASHBOARD API CLIENT: READY")
    print("NEXT STEP: REUSABLE UI COMPONENTS")
    print("=" * 65)


# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    try:

        run_api_client_tests()

    except APIClientError as error:

        print("\nAPI CLIENT TEST FAILED")
        print(f"Error: {error.message}")
        print(f"HTTP status: {error.status_code}")

        raise SystemExit(1) from error


# ============================================================
# END OF DASHBOARD API CLIENT
# ============================================================
