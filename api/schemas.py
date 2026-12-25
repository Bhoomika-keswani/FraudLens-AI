
# ==========================================
# FraudLens-AI
# Phase 12: FastAPI Backend
# File: api/schemas.py
# ==========================================

from typing import Literal, Annotated

from pydantic import (
    BaseModel,
    Field,
    ConfigDict,
    FiniteFloat
)


# ==========================================
# 1. Constants and Reusable Types
# ==========================================

FEATURE_NAMES = [
    "Time",
    *[f"V{i}" for i in range(1, 29)],
    "Amount"
]

MAX_BATCH_SIZE = 1000

NonNegativeFloat = Annotated[
    FiniteFloat,
    Field(ge=0)
]

FraudScore = Annotated[
    FiniteFloat,
    Field(ge=0, le=1)
]

PredictionClass = Literal[0, 1]

PredictionLabel = Literal[
    "Legitimate",
    "Fraud"
]

RiskLevel = Literal[
    "Low",
    "Medium",
    "High"
]


# ==========================================
# 2. Base Schema Configuration
# ==========================================

class StrictSchema(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False
    )


# ==========================================
# 3. Single Transaction Input Schema
# ==========================================

class TransactionInput(StrictSchema):

    transaction_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
        description="Optional transaction identifier"
    )

    Time: NonNegativeFloat = Field(
        description=(
            "Seconds elapsed since the first "
            "transaction in the dataset"
        )
    )

    V1: FiniteFloat
    V2: FiniteFloat
    V3: FiniteFloat
    V4: FiniteFloat
    V5: FiniteFloat
    V6: FiniteFloat
    V7: FiniteFloat
    V8: FiniteFloat
    V9: FiniteFloat
    V10: FiniteFloat
    V11: FiniteFloat
    V12: FiniteFloat
    V13: FiniteFloat
    V14: FiniteFloat
    V15: FiniteFloat
    V16: FiniteFloat
    V17: FiniteFloat
    V18: FiniteFloat
    V19: FiniteFloat
    V20: FiniteFloat
    V21: FiniteFloat
    V22: FiniteFloat
    V23: FiniteFloat
    V24: FiniteFloat
    V25: FiniteFloat
    V26: FiniteFloat
    V27: FiniteFloat
    V28: FiniteFloat

    Amount: NonNegativeFloat = Field(
        description="Original transaction amount"
    )

    def to_feature_dict(self) -> dict[str, float]:

        return {
            feature: float(getattr(self, feature))
            for feature in FEATURE_NAMES
        }


# ==========================================
# 4. Batch Transaction Input Schema
# ==========================================

class BatchTransactionInput(StrictSchema):

    transactions: list[TransactionInput] = Field(
        min_length=1,
        max_length=MAX_BATCH_SIZE,
        description=(
            "List of transactions to classify. "
            "Maximum 1000 transactions per request."
        )
    )


# ==========================================
# 5. Single Prediction Response
# ==========================================

class PredictionResponse(StrictSchema):

    transaction_id: str | None = None

    prediction: PredictionClass

    prediction_label: PredictionLabel

    fraud_score: FraudScore

    decision_threshold: FraudScore

    effective_threshold: FraudScore

    score_tolerance: NonNegativeFloat

    risk_level: RiskLevel

    model_name: str

    model_version: str

    score_calibrated: bool = False

    processing_time_ms: NonNegativeFloat


# ==========================================
# 6. Batch Prediction Response
# ==========================================

class BatchPredictionResponse(StrictSchema):

    total_transactions: int = Field(ge=1)

    legitimate_transactions: int = Field(ge=0)

    fraudulent_transactions: int = Field(ge=0)

    fraud_flag_rate: FraudScore

    predictions: list[PredictionResponse]

    total_processing_time_ms: NonNegativeFloat

    model_name: str

    model_version: str


# ==========================================
# 7. SHAP Explanation Input
# ==========================================

class ExplanationRequest(StrictSchema):

    transaction: TransactionInput

    top_n: int = Field(
        default=10,
        ge=1,
        le=30,
        description=(
            "Number of influential features "
            "to include in the explanation"
        )
    )


# ==========================================
# 8. Individual Feature Contribution
# ==========================================

class FeatureContribution(StrictSchema):

    rank: int = Field(ge=1)

    feature: str

    model_input_value: FiniteFloat

    shap_value: FiniteFloat

    absolute_shap_value: NonNegativeFloat

    direction: Literal[
        "Increases Fraud Score",
        "Decreases Fraud Score",
        "No Contribution"
    ]


# ==========================================
# 9. SHAP Explanation Response
# ==========================================

class ExplanationResponse(StrictSchema):

    prediction: PredictionResponse

    explainer_type: str = "TreeExplainer"

    explained_class: Literal[1] = 1

    base_value: FraudScore

    total_shap_contribution: FiniteFloat

    reconstructed_score: FiniteFloat

    additivity_error: NonNegativeFloat

    additivity_verified: bool

    top_features: list[FeatureContribution]

    explanation_time_ms: NonNegativeFloat

    interpretation_note: str = (
        "SHAP explains model behavior, not the "
        "real-world cause of fraud."
    )


# ==========================================
# 10. Health Check Response
# ==========================================

class HealthResponse(StrictSchema):

    status: Literal[
        "healthy",
        "degraded",
        "unhealthy"
    ]

    project_name: str = "FraudLens-AI"

    model_loaded: bool

    scaler_loaded: bool

    shap_ready: bool

    analytics_ready: bool

    model_version: str | None = None

    timestamp_utc: str


# ==========================================
# 11. Model Information Response
# ==========================================

class ModelInfoResponse(StrictSchema):

    project_name: str = "FraudLens-AI"

    model_name: str

    model_version: str

    selection_strategy: str

    decision_threshold: FraudScore

    effective_threshold: FraudScore

    score_tolerance: NonNegativeFloat

    number_of_features: int = Field(ge=1)

    feature_names: list[str]

    scaled_columns: list[str]

    score_calibrated: bool

    model_bundle_sha256: str

    input_format: str = (
        "Raw Time and Amount with "
        "original V1-V28 PCA features"
    )


# ==========================================
# 12. Official Test Metrics Response
# ==========================================

class ModelMetricsResponse(StrictSchema):

    model_name: str

    model_version: str

    evaluation_dataset: str = "Held-out test"

    decision_threshold: FraudScore

    accuracy: FraudScore

    precision: FraudScore

    recall: FraudScore

    f1_score: FraudScore

    f2_score: FraudScore

    roc_auc: FraudScore

    average_precision: FraudScore

    specificity: FraudScore

    balanced_accuracy: FraudScore

    false_positive_rate: FraudScore

    false_negative_rate: FraudScore

    alert_rate: FraudScore

    true_negatives: int = Field(ge=0)

    false_positives: int = Field(ge=0)

    false_negatives: int = Field(ge=0)

    true_positives: int = Field(ge=0)

    test_samples: int = Field(ge=1)


# ==========================================
# 13. Global SHAP Feature Importance
# ==========================================

class GlobalFeatureImportance(StrictSchema):

    rank: int = Field(ge=1)

    feature: str

    mean_absolute_shap: NonNegativeFloat

    mean_signed_shap: FiniteFloat

    relative_importance_percent: FiniteFloat = Field(
        ge=0,
        le=100
    )

    random_forest_importance: FraudScore


class GlobalFeaturesResponse(StrictSchema):

    model_name: str

    model_version: str

    explainer_type: str

    sample_source: str

    sample_size: int = Field(ge=1)

    features: list[GlobalFeatureImportance]


# ==========================================
# 14. Dashboard Analytics Response
# ==========================================

class AnalyticsSummaryResponse(StrictSchema):

    project_name: str = "FraudLens-AI"

    model_name: str

    model_version: str

    total_test_transactions: int = Field(ge=1)

    actual_legitimate_transactions: int = Field(ge=0)

    actual_fraud_transactions: int = Field(ge=0)

    detected_fraud_transactions: int = Field(ge=0)

    missed_fraud_transactions: int = Field(ge=0)

    false_alerts: int = Field(ge=0)

    total_fraud_amount: NonNegativeFloat

    detected_fraud_amount: NonNegativeFloat

    missed_fraud_amount: NonNegativeFloat

    false_alert_amount: NonNegativeFloat

    fraud_amount_detection_rate: FraudScore

    accuracy: FraudScore

    precision: FraudScore

    recall: FraudScore

    f1_score: FraudScore

    roc_auc: FraudScore

    average_precision: FraudScore

    decision_threshold: FraudScore

    score_calibrated: bool


# ==========================================
# 15. API Welcome Response
# ==========================================

class WelcomeResponse(StrictSchema):

    project_name: str = "FraudLens-AI"

    description: str = (
        "Explainable AI-powered credit card "
        "fraud detection API"
    )

    api_version: str

    documentation_url: str = "/docs"

    health_check_url: str = "/health"


# ==========================================
# 16. API Error Response
# ==========================================

class ErrorResponse(StrictSchema):

    detail: str


# ==========================================
# End of Schemas
# ==========================================
