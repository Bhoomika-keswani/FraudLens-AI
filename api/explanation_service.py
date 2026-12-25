
# ==================================================
# FraudLens-AI
# Phase 12: FastAPI Backend
# File: api/explanation_service.py
# ==================================================

import time
import threading

import numpy as np
import pandas as pd
import shap

from api.model_service import (
    ModelService,
    BASE_DIR,
    REPORTS_DIR,
    MODEL_BUNDLE_PATH
)

from api.schemas import (
    TransactionInput,
    ExplanationRequest,
    ExplanationResponse,
    FeatureContribution
)


# ==================================================
# 1. Configuration
# ==================================================

ADDITIVITY_TOLERANCE = 1e-6


# ==================================================
# 2. SHAP Explanation Service
# ==================================================

class ExplanationService:

    def __init__(
        self,
        model_service: ModelService
    ):

        self.model_service = model_service

        self.explainer = None
        self.shap_ready = False
        self.base_value = None

        self.feature_names = list(
            model_service.feature_names
        )

        # Protect shared SHAP explainer access.
        self._lock = threading.Lock()

        self.initialize_explainer()


    # ==============================================
    # 3. Initialize SHAP TreeExplainer
    # ==============================================

    def initialize_explainer(self):

        print("=" * 60)
        print("FRAUDLENS-AI - SHAP SERVICE")
        print("=" * 60)

        if not self.model_service.model_loaded:

            raise RuntimeError(
                "Model service is not ready."
            )

        start_time = time.perf_counter()

        self.explainer = shap.TreeExplainer(

            self.model_service.model,

            feature_perturbation=(
                "tree_path_dependent"
            ),

            model_output="raw"
        )

        expected_values = np.asarray(
            self.explainer.expected_value,
            dtype=float
        ).reshape(-1)

        if expected_values.size != 2:

            raise RuntimeError(
                "Expected two SHAP class base values."
            )

        self.base_value = float(
            expected_values[1]
        )

        if not (
            np.isfinite(self.base_value)
            and 0 <= self.base_value <= 1
        ):

            raise RuntimeError(
                "Invalid SHAP base value."
            )

        self.shap_ready = True

        initialization_time_ms = (
            time.perf_counter() - start_time
        ) * 1000

        print("SHAP version:", shap.__version__)

        print("Explainer: TreeExplainer")

        print(
            "Explained class: Fraud (1)"
        )

        print(
            "Number of features:",
            len(self.feature_names)
        )

        print(
            "Base fraud score:",
            f"{self.base_value:.10f}"
        )

        print(
            "Initialization time:",
            f"{initialization_time_ms:.4f} ms"
        )

        print("SHAP explanation service is ready!")
        print("=" * 60)


    # ==============================================
    # 4. Calculate Fraud-Class SHAP Values
    # ==============================================

    def calculate_shap_values(
        self,
        dataframe
    ):

        if not self.shap_ready:

            raise RuntimeError(
                "SHAP service is not ready."
            )

        if list(
            dataframe.columns
        ) != self.feature_names:

            raise ValueError(
                "SHAP input feature order mismatch."
            )

        with self._lock:

            raw_values = (
                self.explainer.shap_values(

                    dataframe,

                    check_additivity=True
                )
            )

        # Support older SHAP list output
        # and newer multidimensional output.

        if isinstance(raw_values, list):

            if len(raw_values) != 2:

                raise RuntimeError(
                    "Unexpected SHAP class count."
                )

            fraud_values = np.asarray(
                raw_values[1],
                dtype=float
            )

        else:

            raw_values = np.asarray(
                raw_values,
                dtype=float
            )

            expected_shape = (
                len(dataframe),
                len(self.feature_names),
                2
            )

            if raw_values.shape != expected_shape:

                raise RuntimeError(
                    f"Unexpected SHAP output shape: "
                    f"{raw_values.shape}"
                )

            fraud_values = raw_values[:, :, 1]

        if fraud_values.shape != (
            len(dataframe),
            len(self.feature_names)
        ):

            raise RuntimeError(
                "Invalid fraud-class SHAP shape."
            )

        if not np.isfinite(
            fraud_values
        ).all():

            raise RuntimeError(
                "SHAP produced invalid values."
            )

        return fraud_values


    # ==============================================
    # 5. Contribution Direction
    # ==============================================

    @staticmethod
    def get_contribution_direction(
        shap_value
    ):

        if shap_value > 0:

            return "Increases Fraud Score"

        elif shap_value < 0:

            return "Decreases Fraud Score"

        return "No Contribution"


    # ==============================================
    # 6. Rank Feature Contributions
    # ==============================================

    def build_feature_contributions(
        self,
        dataframe,
        shap_values,
        top_n
    ):

        feature_values = (
            dataframe.iloc[0].to_numpy()
        )

        contributions = []

        for index, feature in enumerate(
            self.feature_names
        ):

            shap_value = float(
                shap_values[index]
            )

            contributions.append({

                "feature": feature,

                "model_input_value": float(
                    feature_values[index]
                ),

                "shap_value": shap_value,

                "absolute_shap_value": abs(
                    shap_value
                ),

                "direction": (
                    self.get_contribution_direction(
                        shap_value
                    )
                )
            })

        contributions.sort(

            key=lambda item: (
                item["absolute_shap_value"]
            ),

            reverse=True
        )

        return [

            FeatureContribution(
                rank=rank,
                **item
            )

            for rank, item in enumerate(
                contributions[:top_n],
                start=1
            )
        ]


    # ==============================================
    # 7. Generate Transaction Explanation
    # ==============================================

    def explain(
        self,
        request: ExplanationRequest
    ) -> ExplanationResponse:

        start_time = time.perf_counter()

        transaction = request.transaction

        # Preprocess only once.

        dataframe = (
            self.model_service.preprocess(
                [transaction]
            )
        )

        scores = (
            self.model_service.predict_scores(
                dataframe
            )
        )

        predictions = (
            self.model_service.classify_scores(
                scores
            )
        )

        fraud_score = float(scores[0])

        prediction_class = int(
            predictions[0]
        )

        prediction_time_ms = (
            time.perf_counter() - start_time
        ) * 1000

        prediction = (
            self.model_service
            .build_prediction_response(

                transaction=transaction,

                score=fraud_score,

                prediction=prediction_class,

                processing_time_ms=(
                    prediction_time_ms
                )
            )
        )

        # Calculate SHAP contributions.

        shap_values = (
            self.calculate_shap_values(
                dataframe
            )[0]
        )

        total_shap_contribution = float(
            np.sum(shap_values)
        )

        reconstructed_score = (
            self.base_value
            + total_shap_contribution
        )

        additivity_error = abs(
            reconstructed_score
            - fraud_score
        )

        additivity_verified = bool(
            additivity_error
            <= ADDITIVITY_TOLERANCE
        )

        if not additivity_verified:

            raise RuntimeError(
                "SHAP additivity verification failed. "
                f"Error: {additivity_error}"
            )

        top_features = (
            self.build_feature_contributions(

                dataframe=dataframe,

                shap_values=shap_values,

                top_n=request.top_n
            )
        )

        explanation_time_ms = (
            time.perf_counter() - start_time
        ) * 1000

        return ExplanationResponse(

            prediction=prediction,

            explainer_type="TreeExplainer",

            explained_class=1,

            base_value=float(
                self.base_value
            ),

            total_shap_contribution=(
                total_shap_contribution
            ),

            reconstructed_score=float(
                reconstructed_score
            ),

            additivity_error=float(
                additivity_error
            ),

            additivity_verified=(
                additivity_verified
            ),

            top_features=top_features,

            explanation_time_ms=float(
                explanation_time_ms
            ),

            interpretation_note=(
                "SHAP explains model behavior, "
                "not the real-world cause of fraud. "
                "Time and Amount feature values "
                "are scaled model inputs. "
                "V1-V28 are anonymized PCA features. "
                "The fraud score is not calibrated. "
                "Total SHAP contribution includes "
                "all 30 features, even when only "
                "the top features are displayed."
            )
        )


# ==================================================
# 8. Load Real Test Transactions
# ==================================================

def load_test_transactions(
    model_service,
    case_indices
):

    X_test = pd.read_csv(

        BASE_DIR
        / "data"
        / "processed"
        / "X_test.csv"
    )

    official_predictions = pd.read_csv(

        REPORTS_DIR
        / "final_test_predictions.csv"
    )

    assert len(X_test) == len(
        official_predictions
    )

    assert list(
        X_test.columns
    ) == model_service.feature_names

    assert np.array_equal(

        official_predictions[
            "Transaction_Index"
        ].to_numpy(),

        np.arange(len(X_test))
    )

    raw_transactions = X_test.iloc[
        case_indices
    ].copy()

    # Reverse the saved preprocessing.
    # The API expects original Time and Amount.

    inverse_input = raw_transactions[
        model_service.scaled_columns
    ].to_numpy()

    raw_transactions[
        model_service.scaled_columns
    ] = (
        model_service.scaler.inverse_transform(
            inverse_input
        )
    )

    for column in (
        model_service.scaled_columns
    ):

        near_zero_negative = (

            (raw_transactions[column] < 0)

            &

            (raw_transactions[column] >= -1e-9)
        )

        raw_transactions.loc[
            near_zero_negative,
            column
        ] = 0.0

    transactions = []

    for index, row in (
        raw_transactions.iterrows()
    ):

        record = {

            feature: float(row[feature])

            for feature in (
                model_service.feature_names
            )
        }

        record["transaction_id"] = (
            f"TEST-ROW-{index}"
        )

        transactions.append(
            TransactionInput(**record)
        )

    return (
        transactions,
        official_predictions
    )


# ==================================================
# 9. Explanation Service Testing
# ==================================================

def run_service_tests():

    print("\n" + "=" * 60)
    print("FRAUDLENS-AI - SHAP SERVICE TESTING")
    print("=" * 60)

    model_service = ModelService()

    explanation_service = (
        ExplanationService(
            model_service
        )
    )

    # ----------------------------------------------
    # Test 1: SHAP Initialization
    # ----------------------------------------------

    assert explanation_service.shap_ready

    assert len(
        explanation_service.feature_names
    ) == 30

    assert np.isfinite(
        explanation_service.base_value
    )

    print(
        "\nTest 1 - SHAP initialization: PASSED"
    )


    # ----------------------------------------------
    # Test 2: Synthetic Transaction Explanation
    # ----------------------------------------------

    transaction = TransactionInput(

        transaction_id="SHAP-TEST-001",

        Time=3600.0,

        Amount=150.0,

        **{
            f"V{i}": 0.0
            for i in range(1, 29)
        }
    )

    request = ExplanationRequest(

        transaction=transaction,

        top_n=10
    )

    result = explanation_service.explain(
        request
    )

    assert len(result.top_features) == 10

    assert result.additivity_verified

    print(
        "Test 2 - Synthetic explanation: PASSED"
    )

    print("\nSynthetic explanation response:")

    print(
        result.model_dump_json(indent=4)
    )


    # ----------------------------------------------
    # Test 3: Additivity Verification
    # ----------------------------------------------

    assert np.isclose(

        result.base_value
        + result.total_shap_contribution,

        result.prediction.fraud_score,

        atol=ADDITIVITY_TOLERANCE,

        rtol=0
    )

    assert (
        result.additivity_error
        <= ADDITIVITY_TOLERANCE
    )

    print(
        "\nTest 3 - SHAP additivity: PASSED"
    )


    # ----------------------------------------------
    # Test 4: Feature Ranking
    # ----------------------------------------------

    absolute_values = [

        feature.absolute_shap_value

        for feature in result.top_features
    ]

    assert absolute_values == sorted(

        absolute_values,

        reverse=True
    )

    assert [

        feature.rank

        for feature in result.top_features

    ] == list(range(1, 11))

    for feature in result.top_features:

        assert feature.feature in (
            model_service.feature_names
        )

        assert feature.absolute_shap_value == (
            abs(feature.shap_value)
        )

        expected_direction = (
            explanation_service
            .get_contribution_direction(
                feature.shap_value
            )
        )

        assert (
            feature.direction
            == expected_direction
        )

    print(
        "Test 4 - Feature ranking: PASSED"
    )


    # ----------------------------------------------
    # Test 5: All 30 Feature Contributions
    # ----------------------------------------------

    full_result = (
        explanation_service.explain(

            ExplanationRequest(

                transaction=transaction,

                top_n=30
            )
        )
    )

    assert len(
        full_result.top_features
    ) == 30

    assert len({

        feature.feature

        for feature in full_result.top_features

    }) == 30

    contribution_sum = sum(

        feature.shap_value

        for feature in full_result.top_features
    )

    assert np.isclose(

        contribution_sum,

        full_result.total_shap_contribution,

        atol=ADDITIVITY_TOLERANCE,

        rtol=0
    )

    assert np.isclose(

        full_result.prediction.fraud_score,

        result.prediction.fraud_score,

        atol=1e-12,

        rtol=0
    )

    print(
        "Test 5 - All 30 contributions: PASSED"
    )


    # ----------------------------------------------
    # Test 6: Real Test Transaction Explanations
    # ----------------------------------------------

    case_indices = [
        37309,
        520,
        37236,
        0
    ]

    expected_outcomes = [

        "True Positive",

        "True Negative",

        "False Positive",

        "False Negative"
    ]

    transactions, official_predictions = (
        load_test_transactions(

            model_service,

            case_indices
        )
    )

    maximum_additivity_error = 0.0

    explanation_times = []

    for index, transaction, outcome in zip(

        case_indices,

        transactions,

        expected_outcomes
    ):

        official = (
            official_predictions.iloc[index]
        )

        assert official["Outcome"] == outcome

        explanation = (
            explanation_service.explain(

                ExplanationRequest(

                    transaction=transaction,

                    top_n=10
                )
            )
        )

        expected_score = float(
            official["Fraud_Score"]
        )

        expected_prediction = int(
            official["Predicted_Class"]
        )

        assert np.isclose(

            explanation.prediction.fraud_score,

            expected_score,

            atol=1e-12,

            rtol=0
        )

        assert (
            explanation.prediction.prediction
            == expected_prediction
        )

        assert explanation.additivity_verified

        maximum_additivity_error = max(

            maximum_additivity_error,

            explanation.additivity_error
        )

        explanation_times.append(
            explanation.explanation_time_ms
        )

        print("\n" + "-" * 60)

        print("CASE:", outcome)

        print("Transaction index:", index)

        print(
            "Amount:",
            f"{transaction.Amount:.2f}"
        )

        print(
            "Actual class:",
            int(official["Actual_Class"])
        )

        print(
            "Predicted class:",
            explanation.prediction.prediction
        )

        print(
            "Fraud score:",
            f"{explanation.prediction.fraud_score:.10f}"
        )

        print(
            "Base value:",
            f"{explanation.base_value:.10f}"
        )

        print(
            "Total SHAP contribution:",
            f"{explanation.total_shap_contribution:.10f}"
        )

        print(
            "Reconstructed score:",
            f"{explanation.reconstructed_score:.10f}"
        )

        print(
            "Additivity error:",
            explanation.additivity_error
        )

        print(
            "Additivity verification: PASSED"
        )

        print(
            "Official prediction consistency: PASSED"
        )

        print(
            "Explanation time:",
            f"{explanation.explanation_time_ms:.4f} ms"
        )

        print("\nTop five influential features:")

        for feature in (
            explanation.top_features[:5]
        ):

            print(

                f"{feature.rank}. "
                f"{feature.feature}: "
                f"{feature.shap_value:+.10f} "
                f"({feature.direction})"
            )

    print(
        "\nTest 6 - Real transaction explanations: "
        "PASSED"
    )


    # ----------------------------------------------
    # Test 7: Model Artifact Integrity
    # ----------------------------------------------

    current_hash = (
        model_service.calculate_sha256(
            MODEL_BUNDLE_PATH
        )
    )

    assert current_hash == (
        model_service.model_bundle_sha256
    )

    print(
        "Test 7 - Model artifact integrity: PASSED"
    )


    # ----------------------------------------------
    # Final Summary
    # ----------------------------------------------

    print("\n" + "=" * 60)
    print("SHAP SERVICE TESTING COMPLETED!")
    print("=" * 60)

    print("Total tests passed: 7/7")

    print(
        "Model:",
        model_service.configuration["model_name"]
    )

    print(
        "Model version:",
        model_service.configuration["model_version"]
    )

    print(
        "SHAP version:",
        shap.__version__
    )

    print("Explainer: TreeExplainer")

    print(
        "Base fraud score:",
        f"{explanation_service.base_value:.10f}"
    )

    print("Number of features: 30")

    print(
        "Real test transactions explained:",
        len(case_indices)
    )

    print(
        "Maximum additivity error:",
        maximum_additivity_error
    )

    print(
        "Mean explanation processing time:",
        f"{np.mean(explanation_times):.4f} ms"
    )

    print("Real-time explanations: READY")
    print("Feature ranking: VERIFIED")
    print("SHAP additivity: VERIFIED")
    print("Official predictions: VERIFIED")
    print("Model artifact integrity: VERIFIED")
    print("Model retrained: NO")
    print("Threshold changed: NO")

    print("\nNext Step: Analytics Service")

    print("=" * 60)


# ==================================================
# 10. Main Entry Point
# ==================================================

if __name__ == "__main__":

    run_service_tests()


# ==================================================
# END OF EXPLANATION SERVICE
# ==================================================
