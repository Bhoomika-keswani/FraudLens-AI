
# ==================================================
# FraudLens-AI
# Phase 12: FastAPI Backend Development
# File: api/main.py
# ==================================================

import logging

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Annotated

from fastapi import (
    FastAPI,
    HTTPException,
    Request,
    Query
)

from api.model_service import ModelService

from api.explanation_service import (
    ExplanationService
)

from api.analytics_service import (
    AnalyticsService
)

from api.schemas import (
    TransactionInput,
    BatchTransactionInput,
    PredictionResponse,
    BatchPredictionResponse,
    ExplanationRequest,
    ExplanationResponse,
    HealthResponse,
    ModelInfoResponse,
    ModelMetricsResponse,
    AnalyticsSummaryResponse,
    GlobalFeaturesResponse,
    WelcomeResponse,
    ErrorResponse
)


# ==================================================
# 1. Application Configuration
# ==================================================

PROJECT_NAME = "FraudLens-AI"

API_VERSION = "1.0.0"

logger = logging.getLogger("uvicorn.error")


# ==================================================
# 2. Application Lifespan
# ==================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    print("\n" + "=" * 60)
    print("STARTING FRAUDLENS-AI API")
    print("=" * 60)

    try:

        # Load the final model only once
        # per application process.

        app.state.model_service = ModelService()

        # Reuse the same loaded model.

        app.state.explanation_service = (
            ExplanationService(
                app.state.model_service
            )
        )

        app.state.analytics_service = (
            AnalyticsService(
                app.state.model_service
            )
        )

        print("\n" + "=" * 60)
        print("ALL BACKEND SERVICES INITIALIZED")
        print("=" * 60)

        print("Model prediction service: READY")
        print("SHAP explanation service: READY")
        print("Analytics service: READY")

        print(
            "API version:",
            API_VERSION
        )

        print(
            "Swagger UI: "
            "http://127.0.0.1:8000/docs"
        )

        print("=" * 60)

        yield

    except Exception:

        logger.exception(
            "FraudLens-AI application failure."
        )

        raise

    finally:

        print("\n" + "=" * 60)
        print("SHUTTING DOWN FRAUDLENS-AI API")
        print("=" * 60)

        app.state.explanation_service = None
        app.state.analytics_service = None
        app.state.model_service = None

        print("Backend services released.")


# ==================================================
# 3. Swagger API Tags
# ==================================================

TAGS_METADATA = [

    {
        "name": "System",
        "description": (
            "Application information "
            "and system health checks."
        )
    },

    {
        "name": "Model",
        "description": (
            "Final model configuration "
            "and official held-out test metrics."
        )
    },

    {
        "name": "Prediction",
        "description": (
            "Single and batch credit card "
            "fraud detection."
        )
    },

    {
        "name": "Explainable AI",
        "description": (
            "Transaction-level SHAP explanations "
            "for the fraud prediction model."
        )
    },

    {
        "name": "Analytics",
        "description": (
            "Historical fraud detection statistics, "
            "financial analysis and global "
            "feature importance."
        )
    }
]


# ==================================================
# 4. Initialize FastAPI Application
# ==================================================

app = FastAPI(

    title=PROJECT_NAME,

    description="""
## Explainable AI-Powered Credit Card Fraud Detection

FraudLens-AI is a machine learning project for
credit card fraud detection and model explainability.

### Core capabilities

- Random Forest fraud detection
- Optimized decision threshold
- Single transaction prediction
- Batch transaction prediction
- SHAP-based local explanations
- Global feature importance
- Historical fraud amount analysis
- Official held-out test performance

### Input requirements

Every transaction requires 30 model features:

- Time: elapsed seconds since the first transaction
- V1-V28: original anonymized PCA features
- Amount: original transaction amount

Time and Amount are scaled internally using
the original fitted RobustScaler.

Do not submit already scaled Time or Amount.

### Important limitations

Fraud scores are not calibrated probabilities.

SHAP explains model behavior, not the real-world
cause of fraud.

Analytics describe historical test data,
not live banking transactions.

This application is an educational ML prototype,
not a production banking authorization system.
""",

    version=API_VERSION,

    lifespan=lifespan,

    openapi_tags=TAGS_METADATA,

    docs_url="/docs",

    redoc_url="/redoc"
)


# ==================================================
# 5. Common Error Responses
# ==================================================

ERROR_RESPONSES = {

    400: {
        "model": ErrorResponse,
        "description": "Invalid input."
    },

    500: {
        "model": ErrorResponse,
        "description": "Internal service error."
    },

    503: {
        "model": ErrorResponse,
        "description": "Service unavailable."
    }
}


# ==================================================
# 6. Service Access Helpers
# ==================================================

def get_model_service(request: Request):

    service = getattr(

        request.app.state,

        "model_service",

        None
    )

    if (
        service is None
        or not service.model_loaded
        or not service.scaler_loaded
    ):

        raise HTTPException(

            status_code=503,

            detail="Model service is unavailable."
        )

    return service


def get_explanation_service(request: Request):

    service = getattr(

        request.app.state,

        "explanation_service",

        None
    )

    if (
        service is None
        or not service.shap_ready
    ):

        raise HTTPException(

            status_code=503,

            detail=(
                "Explanation service is unavailable."
            )
        )

    return service


def get_analytics_service(request: Request):

    service = getattr(

        request.app.state,

        "analytics_service",

        None
    )

    if (
        service is None
        or not service.analytics_ready
    ):

        raise HTTPException(

            status_code=503,

            detail=(
                "Analytics service is unavailable."
            )
        )

    return service


# ==================================================
# 7. Common Service Execution Helper
# ==================================================

def execute_service(
    operation,
    error_message,
    *args,
    **kwargs
):

    try:

        return operation(
            *args,
            **kwargs
        )

    except HTTPException:

        raise

    except ValueError:

        # Do not expose raw transaction values
        # or internal validation details.

        raise HTTPException(

            status_code=400,

            detail=(
                "Input could not be processed. "
                "Check the feature values "
                "and request limits."
            )
        ) from None

    except Exception as error:

        # Log the error type without recording
        # transaction payloads.

        logger.error(

            "%s Error type: %s",

            error_message,

            type(error).__name__
        )

        raise HTTPException(

            status_code=500,

            detail=error_message

        ) from None


# ==================================================
# 8. Welcome Endpoint
# ==================================================

@app.get(

    "/",

    response_model=WelcomeResponse,

    tags=["System"],

    summary="FraudLens-AI welcome message"
)

def welcome():

    return WelcomeResponse(

        project_name=PROJECT_NAME,

        description=(
            "Explainable AI-powered "
            "credit card fraud detection API"
        ),

        api_version=API_VERSION,

        documentation_url="/docs",

        health_check_url="/health"
    )


# ==================================================
# 9. Health Check Endpoint
# ==================================================

@app.get(

    "/health",

    response_model=HealthResponse,

    tags=["System"],

    summary="Check backend service health"
)

def health_check(request: Request):

    model_service = getattr(

        request.app.state,

        "model_service",

        None
    )

    explanation_service = getattr(

        request.app.state,

        "explanation_service",

        None
    )

    analytics_service = getattr(

        request.app.state,

        "analytics_service",

        None
    )

    model_loaded = bool(

        model_service is not None

        and model_service.model_loaded
    )

    scaler_loaded = bool(

        model_service is not None

        and model_service.scaler_loaded
    )

    shap_ready = bool(

        explanation_service is not None

        and explanation_service.shap_ready
    )

    analytics_ready = bool(

        analytics_service is not None

        and analytics_service.analytics_ready
    )

    if all([

        model_loaded,

        scaler_loaded,

        shap_ready,

        analytics_ready
    ]):

        status = "healthy"

    elif model_loaded and scaler_loaded:

        status = "degraded"

    else:

        status = "unhealthy"

    model_version = (

        model_service.configuration[
            "model_version"
        ]

        if model_loaded

        else None
    )

    return HealthResponse(

        status=status,

        project_name=PROJECT_NAME,

        model_loaded=model_loaded,

        scaler_loaded=scaler_loaded,

        shap_ready=shap_ready,

        analytics_ready=analytics_ready,

        model_version=model_version,

        timestamp_utc=datetime.now(
            timezone.utc
        ).isoformat()
    )


# ==================================================
# 10. Model Information Endpoint
# ==================================================

@app.get(

    "/model/info",

    response_model=ModelInfoResponse,

    responses=ERROR_RESPONSES,

    tags=["Model"],

    summary="Get final model information"
)

def model_info(request: Request):

    service = get_model_service(
        request
    )

    return execute_service(

        service.get_model_info,

        "Unable to retrieve model information."
    )


# ==================================================
# 11. Official Model Metrics Endpoint
# ==================================================

@app.get(

    "/model/metrics",

    response_model=ModelMetricsResponse,

    responses=ERROR_RESPONSES,

    tags=["Model"],

    summary="Get official held-out test metrics"
)

def model_metrics(request: Request):

    service = get_analytics_service(
        request
    )

    return execute_service(

        service.get_model_metrics,

        "Unable to retrieve model metrics."
    )


# ==================================================
# 12. Single Prediction Endpoint
# ==================================================

@app.post(

    "/predict",

    response_model=PredictionResponse,

    responses=ERROR_RESPONSES,

    tags=["Prediction"],

    summary="Predict a single transaction"
)

def predict_transaction(

    transaction: TransactionInput,

    request: Request
):

    service = get_model_service(
        request
    )

    return execute_service(

        service.predict,

        "Transaction prediction failed.",

        transaction
    )


# ==================================================
# 13. Batch Prediction Endpoint
# ==================================================

@app.post(

    "/predict/batch",

    response_model=BatchPredictionResponse,

    responses=ERROR_RESPONSES,

    tags=["Prediction"],

    summary="Predict multiple transactions"
)

def predict_batch(

    batch: BatchTransactionInput,

    request: Request
):

    service = get_model_service(
        request
    )

    return execute_service(

        service.predict_batch,

        "Batch prediction failed.",

        batch.transactions
    )


# ==================================================
# 14. SHAP Explanation Endpoint
# ==================================================

@app.post(

    "/explain",

    response_model=ExplanationResponse,

    responses=ERROR_RESPONSES,

    tags=["Explainable AI"],

    summary="Explain a transaction prediction"
)

def explain_transaction(

    explanation_request: ExplanationRequest,

    request: Request
):

    service = get_explanation_service(
        request
    )

    return execute_service(

        service.explain,

        "Transaction explanation failed.",

        explanation_request
    )


# ==================================================
# 15. Analytics Summary Endpoint
# ==================================================

@app.get(

    "/analytics/summary",

    response_model=AnalyticsSummaryResponse,

    responses=ERROR_RESPONSES,

    tags=["Analytics"],

    summary="Get dashboard analytics summary"
)

def analytics_summary(request: Request):

    service = get_analytics_service(
        request
    )

    return execute_service(

        service.get_analytics_summary,

        "Unable to retrieve analytics summary."
    )


# ==================================================
# 16. Global SHAP Features Endpoint
# ==================================================

@app.get(

    "/analytics/features",

    response_model=GlobalFeaturesResponse,

    responses=ERROR_RESPONSES,

    tags=["Analytics"],

    summary="Get global SHAP feature importance"
)

def analytics_features(

    request: Request,

    top_n: Annotated[

        int,

        Query(

            ge=1,

            le=30,

            description=(
                "Number of top influential "
                "features to return."
            )
        )

    ] = 15
):

    service = get_analytics_service(
        request
    )

    return execute_service(

        service.get_global_features,

        "Unable to retrieve feature importance.",

        top_n=top_n
    )


# ==================================================
# 17. Main Entry Point
# ==================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(

        app,

        host="127.0.0.1",

        port=8000,

        log_level="info"
    )


# ==================================================
# END OF FASTAPI APPLICATION
# ==================================================
