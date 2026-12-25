
# ==================================================
# FraudLens-AI
# Phase 12: FastAPI Backend Development
# File: api/model_service.py
# ==================================================

import hashlib
import json
from deployment_support import cloud_mode
import time

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from api.schemas import (
    FEATURE_NAMES,
    MAX_BATCH_SIZE,
    TransactionInput,
    PredictionResponse,
    BatchPredictionResponse,
    ModelInfoResponse
)


# ==================================================
# 1. Project Paths
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

MODEL_BUNDLE_PATH = (
    MODELS_DIR / "fraudlens_model_bundle.joblib"
)

EVALUATION_PATH = (
    REPORTS_DIR / ("public_evaluation.json" if cloud_mode() else "final_evaluation_results.json")
)


# ==================================================
# 2. Model Prediction Service
# ==================================================

class ModelService:

    def __init__(self):

        self.model = None
        self.scaler = None

        self.threshold = None
        self.score_tolerance = None
        self.effective_threshold = None

        self.feature_names = []
        self.scaled_columns = []

        self.configuration = {}
        self.model_bundle_sha256 = None

        self.model_loaded = False
        self.scaler_loaded = False

        self.load_model()


    # ==============================================
    # 3. Calculate Model File Hash
    # ==============================================

    @staticmethod
    def calculate_sha256(file_path):

        sha256 = hashlib.sha256()

        with open(file_path, "rb") as file:

            for chunk in iter(
                lambda: file.read(65536),
                b""
            ):
                sha256.update(chunk)

        return sha256.hexdigest()


    # ==============================================
    # 4. Load Final Model Bundle
    # ==============================================

    def load_model(self):

        print("=" * 60)
        print("FRAUDLENS-AI - MODEL SERVICE")
        print("=" * 60)

        if not MODEL_BUNDLE_PATH.exists():

            raise FileNotFoundError(
                f"Model bundle not found: "
                f"{MODEL_BUNDLE_PATH}"
            )

        if not EVALUATION_PATH.exists():

            raise FileNotFoundError(
                "Official evaluation report not found."
            )

        self.model_bundle_sha256 = (
            self.calculate_sha256(
                MODEL_BUNDLE_PATH
            )
        )

        with open(
            EVALUATION_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            evaluation = json.load(file)

        if not evaluation.get(
            "test_evaluated", False
        ):

            raise RuntimeError(
                "Official test evaluation is missing."
            )

        if self.model_bundle_sha256 != evaluation[
            "model_bundle_sha256"
        ]:

            raise RuntimeError(
                "Model bundle integrity check failed."
            )

        print("Model bundle integrity: VERIFIED")

        # Load only trusted local model artifacts.
        bundle = joblib.load(MODEL_BUNDLE_PATH)

        required_keys = [
            "model",
            "scaler",
            "threshold",
            "score_tolerance",
            "feature_names",
            "scaled_columns",
            "configuration"
        ]

        for key in required_keys:

            if key not in bundle:

                raise KeyError(
                    f"Missing bundle component: {key}"
                )

        self.model = bundle["model"]
        self.scaler = bundle["scaler"]

        self.threshold = float(
            bundle["threshold"]
        )

        self.score_tolerance = float(
            bundle["score_tolerance"]
        )

        self.effective_threshold = (
            self.threshold - self.score_tolerance
        )

        self.feature_names = list(
            bundle["feature_names"]
        )

        self.scaled_columns = list(
            bundle["scaled_columns"]
        )

        self.configuration = bundle[
            "configuration"
        ]

        self.verify_model()

        if self.threshold != float(
            evaluation["decision_threshold"]
        ):

            raise RuntimeError(
                "Decision threshold mismatch."
            )

        if self.score_tolerance != float(
            evaluation["score_tolerance"]
        ):

            raise RuntimeError(
                "Score tolerance mismatch."
            )

        if self.effective_threshold != float(
            evaluation["effective_threshold"]
        ):

            raise RuntimeError(
                "Evaluation decision boundary mismatch."
            )

        self.model_loaded = True
        self.scaler_loaded = True

        print("Random Forest model loaded!")
        print("RobustScaler loaded!")

        print(
            "Model version:",
            self.configuration["model_version"]
        )

        print(
            "Number of features:",
            len(self.feature_names)
        )

        print(
            "Decision threshold:",
            self.threshold
        )

        print(
            "Score tolerance:",
            self.score_tolerance
        )

        print(
            "Effective threshold:",
            self.effective_threshold
        )

        print("Model service is ready!")
        print("=" * 60)


    # ==============================================
    # 5. Verify Model Compatibility
    # ==============================================

    def verify_model(self):

        if self.feature_names != FEATURE_NAMES:

            raise ValueError(
                "API feature order does not match "
                "the trained model."
            )

        if self.scaled_columns != [
            "Time", "Amount"
        ]:

            raise ValueError(
                "Unexpected preprocessing columns."
            )

        if list(self.model.classes_) != [0, 1]:

            raise ValueError(
                "Unexpected model classes."
            )

        if self.model.n_features_in_ != 30:

            raise ValueError(
                "Model must accept 30 features."
            )

        if list(
            self.model.feature_names_in_
        ) != self.feature_names:

            raise ValueError(
                "Model feature names mismatch."
            )

        if self.scaler.n_features_in_ != 2:

            raise ValueError(
                "Scaler must accept two features."
            )

        if hasattr(
            self.scaler,
            "feature_names_in_"
        ):

            if list(
                self.scaler.feature_names_in_
            ) != self.scaled_columns:

                raise ValueError(
                    "Scaler feature order mismatch."
                )

        if self.model.get_params().get(
            "n_jobs"
        ) != 1:

            raise ValueError(
                "Final model must use "
                "single-threaded prediction."
            )

        if not (
            0 <= self.effective_threshold
            <= self.threshold <= 1
        ):

            raise ValueError(
                "Invalid decision threshold."
            )

        if not (
            np.isfinite(self.score_tolerance)
            and self.score_tolerance >= 0
        ):

            raise ValueError(
                "Invalid score tolerance."
            )

        if self.effective_threshold != float(
            self.configuration[
                "effective_threshold"
            ]
        ):

            raise ValueError(
                "Effective threshold mismatch."
            )

        print("Model compatibility: VERIFIED")


    # ==============================================
    # 6. Preprocess Transactions
    # ==============================================

    def preprocess(self, transactions):

        if not (
            self.model_loaded
            and self.scaler_loaded
        ):

            raise RuntimeError(
                "Model service is not ready."
            )

        if not transactions:

            raise ValueError(
                "At least one transaction is required."
            )

        if len(transactions) > MAX_BATCH_SIZE:

            raise ValueError(
                f"Maximum batch size is "
                f"{MAX_BATCH_SIZE}."
            )

        records = [
            transaction.to_feature_dict()
            for transaction in transactions
        ]

        dataframe = pd.DataFrame(
            records,
            columns=self.feature_names,
            dtype=np.float64
        )

        if not np.isfinite(
            dataframe.to_numpy()
        ).all():

            raise ValueError(
                "Transaction contains invalid values."
            )

        # Apply the original fitted RobustScaler.
        # Never fit a new scaler during inference.

        scaler_input = dataframe[
            self.scaled_columns
        ]

        if not hasattr(
            self.scaler,
            "feature_names_in_"
        ):

            scaler_input = scaler_input.to_numpy()

        dataframe[self.scaled_columns] = (
            self.scaler.transform(scaler_input)
        )

        if not np.isfinite(
            dataframe.to_numpy()
        ).all():

            raise ValueError(
                "Preprocessing produced invalid values."
            )

        # Random Forest internally uses float32.
        # Reject values outside its numerical range.

        float32_limit = np.finfo(
            np.float32
        ).max

        if np.any(
            np.abs(dataframe.to_numpy())
            > float32_limit
        ):

            raise ValueError(
                "Input exceeds the model's "
                "supported numerical range."
            )

        return dataframe


    # ==============================================
    # 7. Generate Fraud Scores
    # ==============================================

    def predict_scores(self, dataframe):

        scores = self.model.predict_proba(
            dataframe
        )[:, 1]

        if not np.isfinite(scores).all():

            raise RuntimeError(
                "Model generated invalid scores."
            )

        if np.any(
            (scores < -1e-12)
            | (scores > 1 + 1e-12)
        ):

            raise RuntimeError(
                "Model generated out-of-range scores."
            )

        return np.clip(scores, 0.0, 1.0)


    # ==============================================
    # 8. Classify Fraud Scores
    # ==============================================

    def classify_scores(self, scores):

        return (
            scores >= self.effective_threshold
        ).astype(int)


    # ==============================================
    # 9. Assign Risk Level
    # ==============================================

    def get_risk_level(self, score):

        if score >= self.effective_threshold:

            return "High"

        elif score >= (
            self.effective_threshold / 2
        ):

            return "Medium"

        return "Low"


    # ==============================================
    # 10. Build Prediction Response
    # ==============================================

    def build_prediction_response(
        self,
        transaction,
        score,
        prediction,
        processing_time_ms
    ):

        return PredictionResponse(

            transaction_id=(
                transaction.transaction_id
            ),

            prediction=int(prediction),

            prediction_label=(
                "Fraud"
                if prediction == 1
                else "Legitimate"
            ),

            fraud_score=float(score),

            decision_threshold=float(
                self.threshold
            ),

            effective_threshold=float(
                self.effective_threshold
            ),

            score_tolerance=float(
                self.score_tolerance
            ),

            risk_level=self.get_risk_level(
                float(score)
            ),

            model_name=self.configuration[
                "model_name"
            ],

            model_version=self.configuration[
                "model_version"
            ],

            score_calibrated=False,

            processing_time_ms=float(
                processing_time_ms
            )
        )


    # ==============================================
    # 11. Single Transaction Prediction
    # ==============================================

    def predict(
        self,
        transaction: TransactionInput
    ) -> PredictionResponse:

        start_time = time.perf_counter()

        dataframe = self.preprocess(
            [transaction]
        )

        scores = self.predict_scores(
            dataframe
        )

        predictions = self.classify_scores(
            scores
        )

        processing_time_ms = (
            time.perf_counter() - start_time
        ) * 1000

        return self.build_prediction_response(

            transaction=transaction,

            score=scores[0],

            prediction=predictions[0],

            processing_time_ms=(
                processing_time_ms
            )
        )


    # ==============================================
    # 12. Batch Transaction Prediction
    # ==============================================

    def predict_batch(
        self,
        transactions: list[TransactionInput]
    ) -> BatchPredictionResponse:

        start_time = time.perf_counter()

        dataframe = self.preprocess(
            transactions
        )

        scores = self.predict_scores(
            dataframe
        )

        predictions = self.classify_scores(
            scores
        )

        total_transactions = len(
            transactions
        )

        fraudulent_transactions = int(
            np.sum(predictions == 1)
        )

        legitimate_transactions = int(
            np.sum(predictions == 0)
        )

        fraud_flag_rate = (
            fraudulent_transactions
            / total_transactions
        )

        inference_time_ms = (
            time.perf_counter() - start_time
        ) * 1000

        # Average batch processing time per row.
        # This is not individual measured latency.

        average_processing_time_ms = (
            inference_time_ms
            / total_transactions
        )

        prediction_responses = []

        for transaction, score, prediction in zip(
            transactions,
            scores,
            predictions
        ):

            response = (
                self.build_prediction_response(

                    transaction=transaction,

                    score=score,

                    prediction=prediction,

                    processing_time_ms=(
                        average_processing_time_ms
                    )
                )
            )

            prediction_responses.append(
                response
            )

        total_processing_time_ms = (
            time.perf_counter() - start_time
        ) * 1000

        return BatchPredictionResponse(

            total_transactions=(
                total_transactions
            ),

            legitimate_transactions=(
                legitimate_transactions
            ),

            fraudulent_transactions=(
                fraudulent_transactions
            ),

            fraud_flag_rate=float(
                fraud_flag_rate
            ),

            predictions=prediction_responses,

            total_processing_time_ms=float(
                total_processing_time_ms
            ),

            model_name=self.configuration[
                "model_name"
            ],

            model_version=self.configuration[
                "model_version"
            ]
        )


    # ==============================================
    # 13. Get Model Information
    # ==============================================

    def get_model_info(
        self
    ) -> ModelInfoResponse:

        return ModelInfoResponse(

            project_name="FraudLens-AI",

            model_name=self.configuration[
                "model_name"
            ],

            model_version=self.configuration[
                "model_version"
            ],

            selection_strategy=self.configuration[
                "selection_strategy"
            ],

            decision_threshold=float(
                self.threshold
            ),

            effective_threshold=float(
                self.effective_threshold
            ),

            score_tolerance=float(
                self.score_tolerance
            ),

            number_of_features=len(
                self.feature_names
            ),

            feature_names=self.feature_names,

            scaled_columns=self.scaled_columns,

            score_calibrated=False,

            model_bundle_sha256=(
                self.model_bundle_sha256
            )
        )


# ==================================================
# 14. Model Service Testing
# ==================================================

def run_service_tests():

    print("\n" + "=" * 60)
    print("FRAUDLENS-AI - MODEL SERVICE TESTING")
    print("=" * 60)

    service = ModelService()

    # ----------------------------------------------
    # Test 1: Model Loading
    # ----------------------------------------------

    assert service.model_loaded
    assert service.scaler_loaded
    assert len(service.feature_names) == 30

    print("\nTest 1 - Model loading: PASSED")


    # ----------------------------------------------
    # Test 2: Synthetic Transaction Validation
    # ----------------------------------------------

    synthetic_data = {
        "transaction_id": "TEST-001",
        "Time": 3600.0,
        "Amount": 150.0,
        **{
            f"V{i}": 0.0
            for i in range(1, 29)
        }
    }

    transaction = TransactionInput(
        **synthetic_data
    )

    assert len(
        transaction.to_feature_dict()
    ) == 30

    assert list(
        transaction.to_feature_dict().keys()
    ) == service.feature_names

    print(
        "Test 2 - Transaction validation: PASSED"
    )


    # ----------------------------------------------
    # Test 3: Preprocessing
    # ----------------------------------------------

    processed = service.preprocess(
        [transaction]
    )

    assert processed.shape == (1, 30)

    assert list(
        processed.columns
    ) == service.feature_names

    assert np.isfinite(
        processed.to_numpy()
    ).all()

    assert np.array_equal(
        processed[
            [f"V{i}" for i in range(1, 29)]
        ].to_numpy(),
        np.zeros((1, 28))
    )

    print("Test 3 - Preprocessing: PASSED")


    # ----------------------------------------------
    # Test 4: Single Prediction
    # ----------------------------------------------

    result = service.predict(
        transaction
    )

    assert result.prediction in [0, 1]

    assert 0 <= result.fraud_score <= 1

    assert result.prediction == int(
        result.fraud_score
        >= service.effective_threshold
    )

    assert result.transaction_id == "TEST-001"

    print("Test 4 - Single prediction: PASSED")

    print("\nSynthetic prediction response:")

    print(
        result.model_dump_json(indent=4)
    )


    # ----------------------------------------------
    # Test 5: Batch Prediction
    # ----------------------------------------------

    second_transaction = TransactionInput(
        **{
            **synthetic_data,
            "transaction_id": "TEST-002",
            "Amount": 500.0
        }
    )

    batch_result = service.predict_batch(
        [
            transaction,
            second_transaction
        ]
    )

    assert batch_result.total_transactions == 2

    assert len(
        batch_result.predictions
    ) == 2

    assert (
        batch_result.legitimate_transactions
        + batch_result.fraudulent_transactions
        == 2
    )

    assert np.isclose(
        batch_result.predictions[0].fraud_score,
        result.fraud_score,
        atol=1e-12,
        rtol=0
    )

    assert (
        batch_result.predictions[0].prediction
        == result.prediction
    )

    print("\nTest 5 - Batch prediction: PASSED")

    print("\nBatch prediction response:")

    print(
        batch_result.model_dump_json(indent=4)
    )


    # ----------------------------------------------
    # Test 6: Model Information
    # ----------------------------------------------

    model_info = service.get_model_info()

    assert model_info.number_of_features == 30

    assert model_info.model_bundle_sha256 == (
        service.model_bundle_sha256
    )

    print("\nTest 6 - Model information: PASSED")

    print(
        model_info.model_dump_json(indent=4)
    )


    # ----------------------------------------------
    # Test 7: Decision Threshold Boundary
    # ----------------------------------------------

    boundary = service.effective_threshold

    boundary_scores = np.array([
        np.nextafter(boundary, -np.inf),
        boundary,
        np.nextafter(boundary, np.inf)
    ])

    boundary_predictions = (
        service.classify_scores(
            boundary_scores
        )
    )

    assert np.array_equal(
        boundary_predictions,
        np.array([0, 1, 1])
    )

    print(
        "\nTest 7 - Decision threshold: PASSED"
    )


    # ----------------------------------------------
    # Test 8: Official Test Prediction Consistency
    # ----------------------------------------------

    processed_dir = (
        BASE_DIR / "data" / "processed"
    )

    X_test = pd.read_csv(
        processed_dir / "X_test.csv"
    )

    official_predictions = pd.read_csv(
        REPORTS_DIR
        / "final_test_predictions.csv"
    )

    assert len(X_test) == len(
        official_predictions
    )

    assert np.array_equal(
        official_predictions[
            "Transaction_Index"
        ].to_numpy(),
        np.arange(len(X_test))
    )

    assert list(
        X_test.columns
    ) == service.feature_names

    # Previously selected SHAP case studies.
    # These are used only for inference verification.

    case_indices = [
        37309,
        520,
        37236,
        0
    ]

    raw_transactions = X_test.iloc[
        case_indices
    ].copy()

    # X_test is already scaled.
    # Reverse scaling before sending to the API.

    inverse_input = raw_transactions[
        service.scaled_columns
    ].to_numpy()

    raw_transactions[
        service.scaled_columns
    ] = service.scaler.inverse_transform(
        inverse_input
    )

    # Remove negligible negative roundoff at zero.

    for column in service.scaled_columns:

        near_zero_negative = (
            (raw_transactions[column] < 0)
            & (raw_transactions[column] >= -1e-9)
        )

        raw_transactions.loc[
            near_zero_negative,
            column
        ] = 0.0

    real_transactions = []

    for index, row in raw_transactions.iterrows():

        record = {
            feature: float(row[feature])
            for feature in service.feature_names
        }

        record["transaction_id"] = (
            f"TEST-ROW-{index}"
        )

        real_transactions.append(
            TransactionInput(**record)
        )

    real_batch = service.predict_batch(
        real_transactions
    )

    print("\nOfficial test prediction comparison:")

    for index, prediction in zip(
        case_indices,
        real_batch.predictions
    ):

        official = official_predictions.iloc[
            index
        ]

        expected_score = float(
            official["Fraud_Score"]
        )

        expected_prediction = int(
            official["Predicted_Class"]
        )

        score_matches = np.isclose(
            prediction.fraud_score,
            expected_score,
            atol=1e-12,
            rtol=0
        )

        prediction_matches = (
            prediction.prediction
            == expected_prediction
        )

        print("-" * 50)

        print("Transaction index:", index)

        print(
            "Official fraud score:",
            expected_score
        )

        print(
            "Service fraud score:",
            prediction.fraud_score
        )

        print(
            "Official prediction:",
            expected_prediction
        )

        print(
            "Service prediction:",
            prediction.prediction
        )

        print(
            "Score consistency:",
            "PASSED" if score_matches else "FAILED"
        )

        print(
            "Prediction consistency:",
            "PASSED"
            if prediction_matches
            else "FAILED"
        )

        assert score_matches, (
            f"Score mismatch for row {index}"
        )

        assert prediction_matches, (
            f"Prediction mismatch for row {index}"
        )

    print(
        "\nTest 8 - Official prediction consistency: "
        "PASSED"
    )


    # ----------------------------------------------
    # Test 9: Model Artifact Integrity
    # ----------------------------------------------

    current_hash = service.calculate_sha256(
        MODEL_BUNDLE_PATH
    )

    assert current_hash == (
        service.model_bundle_sha256
    )

    print(
        "Test 9 - Model artifact integrity: PASSED"
    )


    # ----------------------------------------------
    # Final Summary
    # ----------------------------------------------

    print("\n" + "=" * 60)
    print("MODEL SERVICE TESTING COMPLETED!")
    print("=" * 60)

    print("Total tests passed: 9/9")

    print(
        "Model:",
        service.configuration["model_name"]
    )

    print(
        "Model version:",
        service.configuration["model_version"]
    )

    print(
        "Number of features:",
        len(service.feature_names)
    )

    print(
        "Decision threshold:",
        service.threshold
    )

    print(
        "Effective threshold:",
        service.effective_threshold
    )

    print(
        "Maximum batch size:",
        MAX_BATCH_SIZE
    )

    print("Single prediction: READY")
    print("Batch prediction: READY")
    print("Input preprocessing: VERIFIED")
    print("Official prediction consistency: VERIFIED")
    print("Model artifact integrity: VERIFIED")
    print("Model retrained: NO")
    print("Threshold changed: NO")

    print(
        "\nNext Step: SHAP Explanation Service"
    )

    print("=" * 60)


# ==================================================
# 15. Main Entry Point
# ==================================================

if __name__ == "__main__":

    run_service_tests()


# ==================================================
# END OF MODEL SERVICE
# ==================================================
