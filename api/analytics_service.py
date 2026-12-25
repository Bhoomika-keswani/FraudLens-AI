
# ==================================================
# FraudLens-AI
# Phase 12: FastAPI Backend Development
# File: api/analytics_service.py
# ==================================================

import json
from deployment_support import cloud_mode, verify_public_evaluation

import numpy as np
import pandas as pd

from api.model_service import (
    ModelService,
    REPORTS_DIR,
    MODEL_BUNDLE_PATH
)

from api.schemas import (
    ModelMetricsResponse,
    AnalyticsSummaryResponse,
    GlobalFeatureImportance,
    GlobalFeaturesResponse
)


# ==================================================
# 1. Report Paths
# ==================================================

EVALUATION_PATH = (
    REPORTS_DIR / ("public_evaluation.json" if cloud_mode() else "final_evaluation_results.json")
)

SHAP_DASHBOARD_PATH = (
    REPORTS_DIR / ("shap_public_metadata.json" if cloud_mode() else "shap_dashboard_data.json")
)

TEST_PREDICTIONS_PATH = (
    REPORTS_DIR / "final_test_predictions.csv"
)

SHAP_IMPORTANCE_PATH = (
    REPORTS_DIR / ("shap_public_importance.csv" if cloud_mode() else "shap_global_importance.csv")
)


# ==================================================
# 2. Analytics Service
# ==================================================

class AnalyticsService:

    def __init__(
        self,
        model_service: ModelService
    ):

        self.model_service = model_service

        self.evaluation = {}
        self.shap_data = {}

        self.test_predictions = None
        self.shap_importance = None

        self.analytics_ready = False

        self.load_reports()


    # ==============================================
    # 3. Load JSON Report
    # ==============================================

    @staticmethod
    def load_json(file_path):

        if not file_path.exists():

            raise FileNotFoundError(
                f"Report not found: {file_path}"
            )

        with open(
            file_path,
            "r",
            encoding="utf-8"
        ) as file:

            return json.load(file)


    # ==============================================
    # 4. Load Analytics Reports
    # ==============================================

    def load_reports(self):

        print("=" * 60)
        print("FRAUDLENS-AI - ANALYTICS SERVICE")
        print("=" * 60)

        if not self.model_service.model_loaded:

            raise RuntimeError(
                "Model service is not ready."
            )

        self.evaluation = self.load_json(
            EVALUATION_PATH
        )

        self.shap_data = self.load_json(
            SHAP_DASHBOARD_PATH
        )

        if not cloud_mode():
            self.test_predictions = pd.read_csv(TEST_PREDICTIONS_PATH)

        self.shap_importance = pd.read_csv(
            SHAP_IMPORTANCE_PATH
        )

        print("Evaluation report loaded!")
        print("SHAP dashboard report loaded!")
        print("Aggregate evaluation loaded!" if cloud_mode() else "Official test predictions loaded!")
        print("Global SHAP importance loaded!")

        self.verify_reports()

        self.analytics_ready = True

        print(
            "Total test transactions:",
            int(self.evaluation["test_metrics"]["test_samples"])
        )

        print(
            "Global SHAP features:",
            len(self.shap_importance)
        )

        print(
            "SHAP sample size:",
            self.shap_data["global_sample_size"]
        )

        print("Analytics service is ready!")
        print("=" * 60)


    # ==============================================
    # 5. Verify Report Integrity
    # ==============================================

    def verify_reports(self):

        expected_hash = (
            self.model_service.model_bundle_sha256
        )

        configuration = (
            self.model_service.configuration
        )

        if not self.evaluation.get(
            "test_evaluated", False
        ):

            raise RuntimeError(
                "Official test evaluation is missing."
            )

        for report in [
            self.evaluation,
            self.shap_data
        ]:

            if report["model_bundle_sha256"] != (
                expected_hash
            ):

                raise RuntimeError(
                    "Report model hash mismatch."
                )

            if report["model_name"] != (
                configuration["model_name"]
            ):

                raise RuntimeError(
                    "Report model name mismatch."
                )

            if report["model_version"] != (
                configuration["model_version"]
            ):

                raise RuntimeError(
                    "Report model version mismatch."
                )

            if float(
                report["decision_threshold"]
            ) != self.model_service.threshold:

                raise RuntimeError(
                    "Report threshold mismatch."
                )

            if float(
                report["score_tolerance"]
            ) != self.model_service.score_tolerance:

                raise RuntimeError(
                    "Report score tolerance mismatch."
                )

            if float(
                report["effective_threshold"]
            ) != self.model_service.effective_threshold:

                raise RuntimeError(
                    "Report effective threshold mismatch."
                )

        if cloud_mode():
            verify_public_evaluation(self.evaluation)
            print("Aggregate counts and financial metrics: VERIFIED")
        else:
            self.verify_test_predictions()
        self.verify_shap_importance()

        print("Report consistency: VERIFIED")


    # ==============================================
    # 6. Verify Official Test Predictions
    # ==============================================

    def verify_test_predictions(self):

        required_columns = [

            "Transaction_Index",
            "Time",
            "Amount",
            "Actual_Class",
            "Predicted_Class",
            "Fraud_Score",
            "Outcome"
        ]

        for column in required_columns:

            if column not in (
                self.test_predictions.columns
            ):

                raise ValueError(
                    f"Missing prediction column: "
                    f"{column}"
                )

        metrics = self.evaluation[
            "test_metrics"
        ]

        if len(self.test_predictions) != int(
            metrics["test_samples"]
        ):

            raise RuntimeError(
                "Test sample count mismatch."
            )

        if not np.array_equal(

            self.test_predictions[
                "Transaction_Index"
            ].to_numpy(),

            np.arange(
                len(self.test_predictions)
            )
        ):

            raise RuntimeError(
                "Transaction index mismatch."
            )

        actual = self.test_predictions[
            "Actual_Class"
        ].to_numpy()

        predicted = self.test_predictions[
            "Predicted_Class"
        ].to_numpy()

        scores = self.test_predictions[
            "Fraud_Score"
        ].to_numpy(dtype=float)

        amounts = self.test_predictions[
            "Amount"
        ].to_numpy(dtype=float)

        if not np.isin(
            actual, [0, 1]
        ).all():

            raise ValueError(
                "Invalid actual class labels."
            )

        if not np.isin(
            predicted, [0, 1]
        ).all():

            raise ValueError(
                "Invalid predicted class labels."
            )

        if not np.isfinite(scores).all():

            raise ValueError(
                "Invalid fraud scores."
            )

        if np.any(
            (scores < -1e-12)
            | (scores > 1 + 1e-12)
        ):

            raise ValueError(
                "Fraud scores outside valid range."
            )

        if not np.isfinite(amounts).all():

            raise ValueError(
                "Invalid transaction amounts."
            )

        if np.any(amounts < -1e-9):

            raise ValueError(
                "Negative transaction amount."
            )

        expected_predictions = (
            self.model_service.classify_scores(
                scores
            )
        )

        if not np.array_equal(
            predicted,
            expected_predictions
        ):

            raise RuntimeError(
                "Saved predictions do not match "
                "the decision threshold."
            )

        calculated_counts = {

            "true_negatives": int(
                np.sum(
                    (actual == 0)
                    & (predicted == 0)
                )
            ),

            "false_positives": int(
                np.sum(
                    (actual == 0)
                    & (predicted == 1)
                )
            ),

            "false_negatives": int(
                np.sum(
                    (actual == 1)
                    & (predicted == 0)
                )
            ),

            "true_positives": int(
                np.sum(
                    (actual == 1)
                    & (predicted == 1)
                )
            )
        }

        for name, value in (
            calculated_counts.items()
        ):

            if value != int(metrics[name]):

                raise RuntimeError(
                    f"Confusion matrix mismatch: "
                    f"{name}"
                )

        expected_outcomes = np.select(

            [
                (actual == 0) & (predicted == 0),
                (actual == 0) & (predicted == 1),
                (actual == 1) & (predicted == 0),
                (actual == 1) & (predicted == 1)
            ],

            [
                "True Negative",
                "False Positive",
                "False Negative",
                "True Positive"
            ],

            default="Unknown"
        )

        if not np.array_equal(

            expected_outcomes,

            self.test_predictions[
                "Outcome"
            ].to_numpy()
        ):

            raise RuntimeError(
                "Prediction outcome mismatch."
            )

        print("Official predictions: VERIFIED")
        print("Confusion matrix: VERIFIED")


    # ==============================================
    # 7. Verify Global SHAP Importance
    # ==============================================

    def verify_shap_importance(self):

        required_columns = [

            "Rank",
            "Feature",
            "Mean_Absolute_SHAP",
            "Mean_Signed_SHAP",
            "Relative_Importance_Percent",
            "Random_Forest_Importance"
        ]

        for column in required_columns:

            if column not in (
                self.shap_importance.columns
            ):

                raise ValueError(
                    f"Missing SHAP column: {column}"
                )

        importance = self.shap_importance

        if len(importance) != 30:

            raise RuntimeError(
                "Expected 30 SHAP features."
            )

        if set(
            importance["Feature"]
        ) != set(
            self.model_service.feature_names
        ):

            raise RuntimeError(
                "SHAP feature names mismatch."
            )

        if not np.array_equal(

            importance["Rank"].to_numpy(),

            np.arange(1, 31)
        ):

            raise RuntimeError(
                "Invalid SHAP feature ranking."
            )

        numeric_columns = [

            "Mean_Absolute_SHAP",
            "Mean_Signed_SHAP",
            "Relative_Importance_Percent",
            "Random_Forest_Importance"
        ]

        if not np.isfinite(

            importance[
                numeric_columns
            ].to_numpy(dtype=float)

        ).all():

            raise ValueError(
                "Invalid SHAP importance values."
            )

        if (
            importance["Mean_Absolute_SHAP"] < 0
        ).any():

            raise ValueError(
                "Negative absolute SHAP importance."
            )

        if not importance[
            "Mean_Absolute_SHAP"
        ].is_monotonic_decreasing:

            raise RuntimeError(
                "SHAP importance ranking mismatch."
            )

        if not np.isclose(

            importance[
                "Relative_Importance_Percent"
            ].sum(),

            100.0,

            atol=1e-4,

            rtol=0
        ):

            raise RuntimeError(
                "Relative importance must total 100%."
            )

        if not np.isclose(

            importance[
                "Random_Forest_Importance"
            ].sum(),

            1.0,

            atol=1e-6,

            rtol=0
        ):

            raise RuntimeError(
                "Random Forest importance mismatch."
            )

        print("Global SHAP importance: VERIFIED")


    # ==============================================
    # 8. Get Official Model Metrics
    # ==============================================

    def get_model_metrics(
        self
    ) -> ModelMetricsResponse:

        metrics = self.evaluation[
            "test_metrics"
        ]

        return ModelMetricsResponse(

            model_name=self.evaluation[
                "model_name"
            ],

            model_version=self.evaluation[
                "model_version"
            ],

            evaluation_dataset="Held-out test",

            decision_threshold=float(
                self.model_service.threshold
            ),

            accuracy=float(
                metrics["accuracy"]
            ),

            precision=float(
                metrics["precision"]
            ),

            recall=float(
                metrics["recall"]
            ),

            f1_score=float(
                metrics["f1_score"]
            ),

            f2_score=float(
                metrics["f2_score"]
            ),

            roc_auc=float(
                metrics["roc_auc"]
            ),

            average_precision=float(
                metrics["average_precision"]
            ),

            specificity=float(
                metrics["specificity"]
            ),

            balanced_accuracy=float(
                metrics["balanced_accuracy"]
            ),

            false_positive_rate=float(
                metrics["false_positive_rate"]
            ),

            false_negative_rate=float(
                metrics["false_negative_rate"]
            ),

            alert_rate=float(
                metrics["alert_rate"]
            ),

            true_negatives=int(
                metrics["true_negatives"]
            ),

            false_positives=int(
                metrics["false_positives"]
            ),

            false_negatives=int(
                metrics["false_negatives"]
            ),

            true_positives=int(
                metrics["true_positives"]
            ),

            test_samples=int(
                metrics["test_samples"]
            )
        )


    # ==============================================
    # 9. Fraud Amount Analysis
    # ==============================================

    def get_amount_analysis(self):

        if cloud_mode():
            return dict(self.evaluation["public_amount_analysis"])

        dataframe = self.test_predictions

        actual = dataframe["Actual_Class"]
        predicted = dataframe["Predicted_Class"]

        # Clip negligible negative roundoff to zero.

        amounts = dataframe[
            "Amount"
        ].clip(lower=0)

        total_fraud_amount = float(

            amounts[
                actual == 1
            ].sum()
        )

        detected_fraud_amount = float(

            amounts[
                (actual == 1)
                & (predicted == 1)
            ].sum()
        )

        missed_fraud_amount = float(

            amounts[
                (actual == 1)
                & (predicted == 0)
            ].sum()
        )

        false_alert_amount = float(

            amounts[
                (actual == 0)
                & (predicted == 1)
            ].sum()
        )

        if total_fraud_amount > 0:

            detection_rate = (
                detected_fraud_amount
                / total_fraud_amount
            )

        else:

            detection_rate = 0.0

        return {

            "total_fraud_amount": round(
                total_fraud_amount, 2
            ),

            "detected_fraud_amount": round(
                detected_fraud_amount, 2
            ),

            "missed_fraud_amount": round(
                missed_fraud_amount, 2
            ),

            "false_alert_amount": round(
                false_alert_amount, 2
            ),

            "fraud_amount_detection_rate": float(
                detection_rate
            )
        }


    # ==============================================
    # 10. Dashboard Analytics Summary
    # ==============================================

    def get_analytics_summary(
        self
    ) -> AnalyticsSummaryResponse:

        metrics = self.get_model_metrics()

        amounts = self.get_amount_analysis()

        return AnalyticsSummaryResponse(

            project_name="FraudLens-AI",

            model_name=metrics.model_name,

            model_version=metrics.model_version,

            total_test_transactions=(
                metrics.test_samples
            ),

            actual_legitimate_transactions=(

                metrics.true_negatives
                + metrics.false_positives
            ),

            actual_fraud_transactions=(

                metrics.true_positives
                + metrics.false_negatives
            ),

            detected_fraud_transactions=(
                metrics.true_positives
            ),

            missed_fraud_transactions=(
                metrics.false_negatives
            ),

            false_alerts=(
                metrics.false_positives
            ),

            total_fraud_amount=amounts[
                "total_fraud_amount"
            ],

            detected_fraud_amount=amounts[
                "detected_fraud_amount"
            ],

            missed_fraud_amount=amounts[
                "missed_fraud_amount"
            ],

            false_alert_amount=amounts[
                "false_alert_amount"
            ],

            fraud_amount_detection_rate=amounts[
                "fraud_amount_detection_rate"
            ],

            accuracy=metrics.accuracy,

            precision=metrics.precision,

            recall=metrics.recall,

            f1_score=metrics.f1_score,

            roc_auc=metrics.roc_auc,

            average_precision=(
                metrics.average_precision
            ),

            decision_threshold=(
                metrics.decision_threshold
            ),

            score_calibrated=False
        )


    # ==============================================
    # 11. Global SHAP Feature Importance
    # ==============================================

    def get_global_features(
        self,
        top_n: int = 15
    ) -> GlobalFeaturesResponse:

        if not 1 <= top_n <= 30:

            raise ValueError(
                "top_n must be between 1 and 30."
            )

        features = []

        selected = self.shap_importance.head(
            top_n
        )

        for _, row in selected.iterrows():

            feature = GlobalFeatureImportance(

                rank=int(
                    row["Rank"]
                ),

                feature=str(
                    row["Feature"]
                ),

                mean_absolute_shap=float(
                    row["Mean_Absolute_SHAP"]
                ),

                mean_signed_shap=float(
                    row["Mean_Signed_SHAP"]
                ),

                relative_importance_percent=float(
                    row["Relative_Importance_Percent"]
                ),

                random_forest_importance=float(
                    row["Random_Forest_Importance"]
                )
            )

            features.append(feature)

        return GlobalFeaturesResponse(

            model_name=self.shap_data[
                "model_name"
            ],

            model_version=self.shap_data[
                "model_version"
            ],

            explainer_type=self.shap_data[
                "explainer_type"
            ],

            sample_source=self.shap_data[
                "global_sample_source"
            ],

            sample_size=int(
                self.shap_data[
                    "global_sample_size"
                ]
            ),

            features=features
        )


# ==================================================
# 12. Analytics Service Testing
# ==================================================

def run_service_tests():

    print("\n" + "=" * 60)
    print("FRAUDLENS-AI - ANALYTICS SERVICE TESTING")
    print("=" * 60)

    model_service = ModelService()

    analytics = AnalyticsService(
        model_service
    )


    # ----------------------------------------------
    # Test 1: Report Loading
    # ----------------------------------------------

    assert analytics.analytics_ready

    assert len(
        analytics.test_predictions
    ) == 42559

    assert len(
        analytics.shap_importance
    ) == 30

    print(
        "\nTest 1 - Report loading: PASSED"
    )


    # ----------------------------------------------
    # Test 2: Official Model Metrics
    # ----------------------------------------------

    metrics = analytics.get_model_metrics()

    assert metrics.test_samples == 42559

    assert np.isclose(
        metrics.accuracy,
        42532 / 42559,
        atol=1e-12,
        rtol=0
    )

    assert np.isclose(
        metrics.precision,
        56 / 68,
        atol=1e-12,
        rtol=0
    )

    assert np.isclose(
        metrics.recall,
        56 / 71,
        atol=1e-12,
        rtol=0
    )

    print(
        "Test 2 - Official model metrics: PASSED"
    )

    print("\nOfficial model metrics:")

    print(
        metrics.model_dump_json(indent=4)
    )


    # ----------------------------------------------
    # Test 3: Confusion Matrix
    # ----------------------------------------------

    assert metrics.true_negatives == 42476

    assert metrics.false_positives == 12

    assert metrics.false_negatives == 15

    assert metrics.true_positives == 56

    assert (

        metrics.true_negatives
        + metrics.false_positives
        + metrics.false_negatives
        + metrics.true_positives

    ) == metrics.test_samples

    print(
        "\nTest 3 - Confusion matrix: PASSED"
    )


    # ----------------------------------------------
    # Test 4: Financial Amount Analysis
    # ----------------------------------------------

    amounts = analytics.get_amount_analysis()

    expected_amounts = {

        "total_fraud_amount": 9240.67,

        "detected_fraud_amount": 6001.87,

        "missed_fraud_amount": 3238.80,

        "false_alert_amount": 1555.18
    }

    for name, expected in (
        expected_amounts.items()
    ):

        assert np.isclose(

            amounts[name],

            expected,

            atol=0.01,

            rtol=0

        ), f"Amount mismatch: {name}"

    assert np.isclose(

        amounts["total_fraud_amount"],

        amounts["detected_fraud_amount"]
        + amounts["missed_fraud_amount"],

        atol=0.01,

        rtol=0
    )

    assert np.isclose(

        amounts["fraud_amount_detection_rate"],

        6001.87 / 9240.67,

        atol=1e-6,

        rtol=0
    )

    print(
        "Test 4 - Financial amount analysis: PASSED"
    )

    print("\nFraud amount analysis:")

    print(
        json.dumps(amounts, indent=4)
    )


    # ----------------------------------------------
    # Test 5: Dashboard Analytics Summary
    # ----------------------------------------------

    summary = analytics.get_analytics_summary()

    assert summary.total_test_transactions == 42559

    assert summary.actual_legitimate_transactions == 42488

    assert summary.actual_fraud_transactions == 71

    assert summary.detected_fraud_transactions == 56

    assert summary.missed_fraud_transactions == 15

    assert summary.false_alerts == 12

    assert not summary.score_calibrated

    print(
        "\nTest 5 - Dashboard summary: PASSED"
    )

    print("\nDashboard analytics response:")

    print(
        summary.model_dump_json(indent=4)
    )


    # ----------------------------------------------
    # Test 6: Global SHAP Feature Importance
    # ----------------------------------------------

    global_features = (
        analytics.get_global_features(
            top_n=15
        )
    )

    assert len(
        global_features.features
    ) == 15

    assert global_features.sample_size == 1000

    expected_top_five = [

        "V14",
        "V17",
        "V12",
        "V10",
        "V1"
    ]

    actual_top_five = [

        feature.feature

        for feature in (
            global_features.features[:5]
        )
    ]

    assert (
        actual_top_five == expected_top_five
    )

    print(
        "\nTest 6 - Global SHAP features: PASSED"
    )

    print("\nTop five global SHAP features:")

    for feature in (
        global_features.features[:5]
    ):

        print(

            f"{feature.rank}. "
            f"{feature.feature}: "
            f"{feature.mean_absolute_shap:.8f}"
        )


    # ----------------------------------------------
    # Test 7: All 30 Features
    # ----------------------------------------------

    all_features = (
        analytics.get_global_features(
            top_n=30
        )
    )

    assert len(
        all_features.features
    ) == 30

    importance_total = sum(

        feature.relative_importance_percent

        for feature in all_features.features
    )

    assert np.isclose(

        importance_total,

        100.0,

        atol=1e-4,

        rtol=0
    )

    print(
        "\nTest 7 - All 30 features: PASSED"
    )


    # ----------------------------------------------
    # Test 8: Invalid Feature Limit
    # ----------------------------------------------

    for invalid_limit in [0, 31]:

        try:

            analytics.get_global_features(
                top_n=invalid_limit
            )

        except ValueError:

            pass

        else:

            raise AssertionError(
                "Invalid top_n was accepted."
            )

    print(
        "Test 8 - Feature limit validation: PASSED"
    )


    # ----------------------------------------------
    # Test 9: Model Artifact Integrity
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
        "Test 9 - Model artifact integrity: PASSED"
    )


    # ----------------------------------------------
    # Final Summary
    # ----------------------------------------------

    print("\n" + "=" * 60)
    print("ANALYTICS SERVICE TESTING COMPLETED!")
    print("=" * 60)

    print("Total tests passed: 9/9")

    print(
        "Model:",
        metrics.model_name
    )

    print(
        "Model version:",
        metrics.model_version
    )

    print(
        "Total test transactions:",
        metrics.test_samples
    )

    print(
        "Accuracy:",
        f"{metrics.accuracy:.4%}"
    )

    print(
        "Precision:",
        f"{metrics.precision:.4%}"
    )

    print(
        "Recall:",
        f"{metrics.recall:.4%}"
    )

    print(
        "F1 score:",
        f"{metrics.f1_score:.4%}"
    )

    print(
        "Detected fraud transactions:",
        metrics.true_positives
    )

    print(
        "Missed fraud transactions:",
        metrics.false_negatives
    )

    print(
        "False alerts:",
        metrics.false_positives
    )

    print(
        "Total fraud amount:",
        f"{summary.total_fraud_amount:,.2f}"
    )

    print(
        "Detected fraud amount:",
        f"{summary.detected_fraud_amount:,.2f}"
    )

    print(
        "Missed fraud amount:",
        f"{summary.missed_fraud_amount:,.2f}"
    )

    print(
        "Fraud amount detection rate:",
        f"{summary.fraud_amount_detection_rate:.2%}"
    )

    print("Global SHAP features: 30")

    print("Official model metrics: READY")
    print("Dashboard analytics: READY")
    print("Financial analysis: READY")
    print("Global feature importance: READY")
    print("Model artifact integrity: VERIFIED")
    print("Model retrained: NO")
    print("Threshold changed: NO")

    print("\nNext Step: FastAPI Main Application")

    print("=" * 60)


# ==================================================
# 13. Main Entry Point
# ==================================================

if __name__ == "__main__":

    run_service_tests()


# ==================================================
# END OF ANALYTICS SERVICE
# ==================================================
