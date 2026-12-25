"""
FraudLens-AI
About Project Dashboard Page

Project documentation, architecture, methodology,
technology stack and responsible AI information.
"""

import math

import pandas as pd
import streamlit as st

from dashboard.config import (
    PROJECT_NAME,
    APP_VERSION,
    PROJECT_DISCLAIMER,
    MODEL_SCORE_NOTE,
    SHAP_INTERPRETATION_NOTE,
)

from dashboard.api_client import (
    FraudLensAPIClient,
    APIClientError,
)

from dashboard.components import (
    render_page_header,
    render_section_header,
    render_kpi_grid,
    render_api_error,
    render_model_notice,
)


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

DEVELOPER_NAME = "Bhoomika Keswani"

GITHUB_URL = (
    "https://github.com/Bhoomika-keswani/FraudLens-AI"
)

PROJECT_TYPE = "Applied Machine Learning & Explainable AI"

DATASET_INFO = {
    "original_transactions": 284807,
    "original_legitimate": 284315,
    "original_fraud": 492,
    "duplicate_rows": 1081,
    "cleaned_transactions": 283726,
    "cleaned_legitimate": 283253,
    "cleaned_fraud": 473,
    "training_samples": 198608,
    "validation_samples": 42559,
    "test_samples": 42559,
    "input_features": 30,
}


TECHNOLOGY_STACK = [
    {
        "Category": "Programming",
        "Technology": "Python",
        "Purpose": "Core application development",
    },
    {
        "Category": "Data Processing",
        "Technology": "Pandas, NumPy",
        "Purpose": "Data cleaning and transformation",
    },
    {
        "Category": "Machine Learning",
        "Technology": "Scikit-learn, XGBoost",
        "Purpose": "Model training and evaluation",
    },
    {
        "Category": "Class Imbalance",
        "Technology": "Imbalanced-learn",
        "Purpose": "Oversampling and SMOTE",
    },
    {
        "Category": "Explainable AI",
        "Technology": "SHAP",
        "Purpose": "Model behavior interpretation",
    },
    {
        "Category": "Backend",
        "Technology": "FastAPI, Uvicorn",
        "Purpose": "REST API and inference service",
    },
    {
        "Category": "Data Validation",
        "Technology": "Pydantic",
        "Purpose": "Request and response validation",
    },
    {
        "Category": "Frontend",
        "Technology": "Streamlit",
        "Purpose": "Interactive fraud dashboard",
    },
    {
        "Category": "Visualization",
        "Technology": "Plotly, Matplotlib, Seaborn",
        "Purpose": "Interactive and static charts",
    },
    {
        "Category": "Model Persistence",
        "Technology": "Joblib",
        "Purpose": "Model and scaler serialization",
    },
    {
        "Category": "Testing",
        "Technology": "Pytest",
        "Purpose": "Automated API testing",
    },
    {
        "Category": "Version Control",
        "Technology": "Git, GitHub",
        "Purpose": "Source code management",
    },
    {
        "Category": "Development",
        "Technology": "VS Code",
        "Purpose": "Project development environment",
    },
]


PIPELINE_STAGES = [
    (
        "Exploratory Data Analysis",
        "Analyze transaction distributions, class imbalance, "
        "missing values, duplicates and feature correlations.",
    ),
    (
        "Data Preprocessing",
        "Remove exact duplicate rows, create stratified splits "
        "and scale Time and Amount using RobustScaler.",
    ),
    (
        "Baseline Modeling",
        "Establish reference performance using Dummy "
        "Classifier and Logistic Regression.",
    ),
    (
        "Imbalance Handling",
        "Evaluate class weighting, random oversampling "
        "and SMOTE using training data only.",
    ),
    (
        "Advanced Modeling",
        "Train Random Forest and XGBoost classifiers.",
    ),
    (
        "Hyperparameter Tuning",
        "Use randomized search and stratified "
        "cross-validation with Average Precision scoring.",
    ),
    (
        "Threshold Optimization",
        "Evaluate validation-set decision thresholds "
        "using F1, F2 and minimum recall objectives.",
    ),
    (
        "Final Model Selection",
        "Select the Random Forest operating point with "
        "minimum false alerts among candidates meeting "
        "the validation recall requirement.",
    ),
    (
        "Held-out Evaluation",
        "Evaluate the locked model on the separate test "
        "dataset without changing its decision threshold.",
    ),
    (
        "Explainable AI",
        "Generate global feature importance and local "
        "transaction explanations using SHAP.",
    ),
    (
        "Backend Development",
        "Expose prediction, batch inference, explanation "
        "and analytics through FastAPI.",
    ),
    (
        "Dashboard Development",
        "Present model outputs and historical evaluation "
        "results through an interactive Streamlit interface.",
    ),
]


# ============================================================
# API DATA
# ============================================================

def fetch_about_data():

    with FraudLensAPIClient() as client:

        model_info = client.get_model_info()

        metrics = client.get_model_metrics()

        analytics = client.get_analytics_summary()

    data = {
        "model_info": model_info,
        "metrics": metrics,
        "analytics": analytics,
    }

    validate_about_data(data)

    return data


def validate_about_data(data):

    required_sections = {
        "model_info",
        "metrics",
        "analytics",
    }

    if not required_sections.issubset(data):

        raise ValueError(
            "Required project information is missing."
        )

    info = data["model_info"]
    metrics = data["metrics"]
    analytics = data["analytics"]

    if info["number_of_features"] != 30:

        raise ValueError(
            "Unexpected model feature count."
        )

    for section in (metrics, analytics):

        if section["model_name"] != info["model_name"]:

            raise ValueError(
                "Model name is inconsistent."
            )

        if section["model_version"] != info["model_version"]:

            raise ValueError(
                "Model version is inconsistent."
            )

        if not math.isclose(
            section["decision_threshold"],
            info["decision_threshold"],
            rel_tol=0,
            abs_tol=1e-12,
        ):

            raise ValueError(
                "Decision threshold is inconsistent."
            )

    metric_names = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "average_precision",
    ]

    for name in metric_names:

        value = metrics[name]

        if not math.isfinite(value) or not 0 <= value <= 1:

            raise ValueError(
                f"Invalid metric: {name}"
            )

    if metrics["test_samples"] != analytics[
        "total_test_transactions"
    ]:

        raise ValueError(
            "Test transaction counts are inconsistent."
        )

    confusion_total = (
        metrics["true_negatives"]
        + metrics["false_positives"]
        + metrics["false_negatives"]
        + metrics["true_positives"]
    )

    if confusion_total != metrics["test_samples"]:

        raise ValueError(
            "Confusion matrix counts are inconsistent."
        )

    if metrics["true_positives"] != analytics[
        "detected_fraud_transactions"
    ]:

        raise ValueError(
            "Detected fraud counts are inconsistent."
        )

    if metrics["false_negatives"] != analytics[
        "missed_fraud_transactions"
    ]:

        raise ValueError(
            "Missed fraud counts are inconsistent."
        )

    if metrics["false_positives"] != analytics[
        "false_alerts"
    ]:

        raise ValueError(
            "False alert counts are inconsistent."
        )

    return True


# ============================================================
# PROJECT INTRODUCTION
# ============================================================

def render_project_introduction():

    render_section_header(
        "Project Introduction",
        "An end-to-end applied machine learning system.",
    )

    st.markdown(
        """
        **FraudLens-AI** is an educational fraud intelligence
        platform designed to identify potentially fraudulent
        credit card transactions using machine learning.

        The project combines classification models,
        explainable AI, financial analytics, REST APIs
        and an interactive dashboard into a single
        integrated application.

        Rather than focusing exclusively on classification
        accuracy, FraudLens-AI evaluates fraud detection
        recall, false alerts, precision and the financial
        value of detected and missed transactions.
        """
    )

    render_kpi_grid(
        [
            {
                "label": "Project Domain",
                "value": "FinTech",
                "description": "Financial fraud detection",
                "color": "primary",
            },
            {
                "label": "AI Approach",
                "value": "Machine Learning",
                "description": "Supervised classification",
                "color": "info",
            },
            {
                "label": "Explainability",
                "value": "SHAP",
                "description": "Model interpretation",
                "color": "success",
            },
        ],
        columns=3,
    )


# ============================================================
# PROBLEM STATEMENT
# ============================================================

def render_problem_statement():

    render_section_header(
        "Problem Statement",
        "Why fraud detection is a challenging ML problem.",
    )

    st.markdown(
        """
        Fraudulent transactions represent a very small
        proportion of credit card activity.

        A classifier that predicts every transaction as
        legitimate can achieve extremely high accuracy
        while failing to detect any fraud.

        Fraud detection therefore requires evaluation
        methods that account for severe class imbalance
        and the consequences of incorrect predictions.
        """
    )

    st.warning(
        "High accuracy alone does not establish "
        "effective fraud detection."
    )

    st.markdown(
        """
        **Project objectives**

        - Detect potentially fraudulent transactions.
        - Reduce unnecessary alerts on legitimate transactions.
        - Evaluate models using imbalance-aware metrics.
        - Explain individual model predictions.
        - Analyze historical financial impact.
        - Provide reusable inference and analytics APIs.
        - Build a transparent interactive dashboard.
        """
    )


# ============================================================
# DATASET INFORMATION
# ============================================================

def render_dataset_information():

    render_section_header(
        "Dataset Information",
        "Historical anonymized credit card transactions.",
    )

    fraud_percentage = (
        DATASET_INFO["original_fraud"]
        / DATASET_INFO["original_transactions"]
        * 100
    )

    render_kpi_grid(
        [
            {
                "label": "Original Transactions",
                "value": "284,807",
                "description": "Before duplicate removal",
                "color": "primary",
            },
            {
                "label": "Original Fraud Cases",
                "value": "492",
                "description": "Positive class",
                "color": "danger",
            },
            {
                "label": "Fraud Prevalence",
                "value": f"{fraud_percentage:.4f}%",
                "description": "Severe class imbalance",
                "color": "warning",
            },
            {
                "label": "Input Features",
                "value": "30",
                "description": "Numerical model inputs",
                "color": "info",
            },
        ],
        columns=4,
    )

    st.markdown("#### Dataset Features")

    feature_table = pd.DataFrame(
        [
            {
                "Feature": "Time",
                "Description": (
                    "Seconds elapsed since the first "
                    "recorded transaction"
                ),
            },
            {
                "Feature": "V1-V28",
                "Description": "Anonymized PCA components",
            },
            {
                "Feature": "Amount",
                "Description": "Transaction amount",
            },
            {
                "Feature": "Class",
                "Description": "Target: 0 legitimate, 1 fraud",
            },
        ]
    )

    st.dataframe(
        feature_table,
        width="stretch",
        hide_index=True,
    )

    st.markdown("#### Dataset Preparation")

    st.write(
        "Exact duplicate rows removed:",
        f"{DATASET_INFO['duplicate_rows']:,}",
    )

    st.write(
        "Transactions after cleaning:",
        f"{DATASET_INFO['cleaned_transactions']:,}",
    )

    split_table = pd.DataFrame(
        [
            {
                "Dataset": "Training",
                "Allocation": "70%",
                "Transactions": 198608,
                "Fraud Cases": 331,
            },
            {
                "Dataset": "Validation",
                "Allocation": "15%",
                "Transactions": 42559,
                "Fraud Cases": 71,
            },
            {
                "Dataset": "Held-out Test",
                "Allocation": "15%",
                "Transactions": 42559,
                "Fraud Cases": 71,
            },
        ]
    )

    st.dataframe(
        split_table,
        width="stretch",
        hide_index=True,
    )

    st.caption(
        "RobustScaler was fitted on the training split "
        "and applied to validation and test data. "
        "Time and Amount are the scaled features."
    )

    st.info(
        "V1-V28 are anonymized PCA components. "
        "Their original real-world meanings are unavailable."
    )

    st.link_button(
        "View Original Dataset",
        "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud",
    )


# ============================================================
# SYSTEM ARCHITECTURE
# ============================================================

def render_system_architecture():

    render_section_header(
        "System Architecture",
        "End-to-end application design.",
    )

    architecture = """
    digraph FraudLens {

        graph [
            rankdir=TB,
            bgcolor="transparent",
            pad=0.3,
            nodesep=0.5,
            ranksep=0.6
        ];

        node [
            shape=box,
            style="rounded,filled",
            fillcolor="#1E293B",
            color="#38BDF8",
            fontcolor="#F8FAFC",
            fontname="Arial",
            fontsize=12,
            margin="0.25,0.15"
        ];

        edge [
            color="#94A3B8",
            arrowsize=0.8
        ];

        dataset [
            label="Historical Credit Card Dataset"
        ];

        eda [
            label="EDA and Data Preprocessing"
        ];

        training [
            label="Model Training and Tuning"
        ];

        selection [
            label="Validation Threshold Optimization"
        ];

        model [
            label="Locked Random Forest Model"
        ];

        evaluation [
            label="Held-out Test Evaluation"
        ];

        artifacts [
            label="Model Bundle and Evaluation Reports"
        ];

        shap [
            label="SHAP Explanation Engine"
        ];

        api [
            label="FastAPI Backend"
        ];

        dashboard [
            label="Streamlit Dashboard",
            fillcolor="#164E63"
        ];

        dataset -> eda;
        eda -> training;
        training -> selection;
        selection -> model;

        model -> evaluation;
        model -> artifacts;
        evaluation -> artifacts;

        artifacts -> api;
        model -> shap;
        shap -> api;

        api -> dashboard;
        dashboard -> api [
            style=dashed,
            constraint=false
        ];
    }
    """

    st.graphviz_chart(
        architecture,
        width="stretch",
    )

    st.caption(
        "Offline training and evaluation are separated "
        "from online inference. The dashboard communicates "
        "with the backend and does not retrain the model."
    )


# ============================================================
# MACHINE LEARNING PIPELINE
# ============================================================

def render_ml_pipeline():

    render_section_header(
        "Machine Learning Pipeline",
        "Development methodology from raw data to application.",
    )

    for index, (title, description) in enumerate(
        PIPELINE_STAGES,
        start=1,
    ):

        with st.expander(
            f"{index:02d}. {title}"
        ):

            st.write(description)

    st.info(
        "Model selection and threshold optimization "
        "were performed using training and validation data. "
        "The final test results were not used to retune "
        "the selected model."
    )


# ============================================================
# TECHNOLOGY STACK
# ============================================================

def render_technology_stack():

    render_section_header(
        "Technology Stack",
        "Tools and frameworks used throughout the project.",
    )

    technology_table = pd.DataFrame(
        TECHNOLOGY_STACK
    )

    st.dataframe(
        technology_table,
        width="stretch",
        hide_index=True,
        height=500,
    )


# ============================================================
# PROJECT CAPABILITIES
# ============================================================

def render_project_capabilities():

    render_section_header(
        "Application Capabilities",
        "Implemented dashboard modules.",
    )

    capabilities = [
        (
            "Overview",
            "Central project metrics and fraud intelligence.",
        ),
        (
            "Fraud Detection",
            "Individual transaction prediction and risk display.",
        ),
        (
            "Batch Analysis",
            "CSV-based prediction for multiple transactions.",
        ),
        (
            "Explainable AI",
            "Global SHAP importance and local explanations.",
        ),
        (
            "Financial Analytics",
            "Detected amounts, missed amounts and false alerts.",
        ),
        (
            "Model Performance",
            "Evaluation metrics, ROC and Precision-Recall curves.",
        ),
        (
            "About Project",
            "Architecture, methodology and project documentation.",
        ),
    ]

    for title, description in capabilities:

        with st.container(border=True):

            st.markdown(f"**{title}**")

            st.write(description)


# ============================================================
# OFFICIAL PROJECT RESULTS
# ============================================================

def render_project_results(data):

    render_section_header(
        "Official Project Results",
        "Performance on the historical held-out test dataset.",
    )

    info = data["model_info"]
    metrics = data["metrics"]
    analytics = data["analytics"]

    render_kpi_grid(
        [
            {
                "label": "Final Model",
                "value": info["model_name"],
                "description": "Selected classifier",
                "color": "primary",
            },
            {
                "label": "Test Transactions",
                "value": f"{metrics['test_samples']:,}",
                "description": "Held-out evaluation",
                "color": "info",
            },
            {
                "label": "Fraud Recall",
                "value": f"{metrics['recall']:.2%}",
                "description": "Actual fraud detected",
                "color": "success",
            },
            {
                "label": "Precision",
                "value": f"{metrics['precision']:.2%}",
                "description": "Correct fraud alerts",
                "color": "primary",
            },
        ],
        columns=4,
    )

    render_kpi_grid(
        [
            {
                "label": "Accuracy",
                "value": f"{metrics['accuracy']:.4%}",
                "description": "Overall classification accuracy",
                "color": "primary",
            },
            {
                "label": "F1 Score",
                "value": f"{metrics['f1_score']:.2%}",
                "description": "Precision-recall balance",
                "color": "info",
            },
            {
                "label": "ROC-AUC",
                "value": f"{metrics['roc_auc']:.2%}",
                "description": "Ranking performance",
                "color": "success",
            },
            {
                "label": "Average Precision",
                "value": f"{metrics['average_precision']:.2%}",
                "description": "Imbalance-aware ranking metric",
                "color": "warning",
            },
        ],
        columns=4,
    )

    detected = metrics["true_positives"]

    missed = metrics["false_negatives"]

    false_alerts = metrics["false_positives"]

    total_fraud = detected + missed

    st.success(
        f"The model correctly detected {detected} "
        f"of {total_fraud} fraudulent transactions."
    )

    st.warning(
        f"The model missed {missed} fraudulent "
        f"transactions and generated {false_alerts} "
        "false alerts."
    )

    amount_rate = analytics[
        "fraud_amount_detection_rate"
    ]

    st.metric(
        "Fraud Amount Detection Rate",
        f"{amount_rate:.2%}",
    )

    st.caption(
        "Detected transaction value does not represent "
        "actual recovered money."
    )

    st.markdown("#### Final Model Configuration")

    st.write(
        "Model version:",
        info["model_version"],
    )

    st.write(
        "Selection strategy:",
        info["selection_strategy"],
    )

    st.write("Decision threshold:")

    st.code(
        str(info["decision_threshold"]),
        language=None,
    )

    st.write("Effective decision threshold:")

    st.code(
        str(info["effective_threshold"]),
        language=None,
    )

    if metrics["recall"] < 0.80:

        st.warning(
            "The 80% validation recall objective "
            "was not maintained on the held-out test dataset."
        )

    with st.expander("View Model Integrity Information"):

        st.write("Model bundle SHA-256:")

        st.code(
            info["model_bundle_sha256"],
            language=None,
        )

        st.json(info)


# ============================================================
# EXPLAINABLE AI
# ============================================================

def render_explainable_ai():

    render_section_header(
        "Explainable Artificial Intelligence",
        "Understanding model behavior using SHAP.",
    )

    st.markdown(
        """
        FraudLens-AI uses **SHAP TreeExplainer** to
        estimate how individual input features contribute
        to the Random Forest fraud score.

        **Global explainability** summarizes feature
        contributions across a sample of validation
        transactions.

        **Local explainability** describes how individual
        features increase or decrease the model score
        for a specific transaction.
        """
    )

    st.latex(
        r"f(x)=\phi_0+\sum_{i=1}^{30}\phi_i"
    )

    st.caption(
        "The reference score plus all 30 SHAP feature "
        "contributions reconstructs the model fraud score."
    )

    st.info(SHAP_INTERPRETATION_NOTE)

    st.caption(
        "A feature contribution describes model behavior, "
        "not evidence that the feature caused fraud."
    )


# ============================================================
# RESPONSIBLE AI AND LIMITATIONS
# ============================================================

def render_project_limitations():

    render_section_header(
        "Responsible AI and Limitations",
        "Important considerations for interpreting results.",
    )

    st.markdown(
        """
        - The dataset contains historical transactions
          rather than live banking activity.

        - The held-out test dataset contains only
          71 actual fraudulent transactions.

        - Random stratified splitting does not establish
          future chronological performance.

        - The 80% validation recall objective was not
          maintained on the test dataset.

        - Fraud scores are not calibrated probabilities.

        - PCA feature anonymization limits real-world
          interpretation.

        - SHAP explanations describe model behavior,
          not causal relationships.

        - Financial results do not measure recovered
          money or actual operational costs.

        - Fraud patterns may change over time.

        - Production use requires additional security,
          monitoring, privacy controls and external validation.
        """
    )

    st.warning(PROJECT_DISCLAIMER)

    st.caption(MODEL_SCORE_NOTE)


# ============================================================
# FUTURE IMPROVEMENTS
# ============================================================

def render_future_improvements():

    render_section_header(
        "Future Improvements",
        "Potential extensions beyond the current prototype.",
    )

    improvements = [
        (
            "Temporal Validation",
            "Evaluate performance using chronological splits.",
        ),
        (
            "Probability Calibration",
            "Investigate calibrated fraud probability estimates.",
        ),
        (
            "Cost-sensitive Learning",
            "Incorporate realistic investigation and fraud costs.",
        ),
        (
            "Model Monitoring",
            "Monitor data drift and model performance changes.",
        ),
        (
            "Production Security",
            "Add authentication, authorization and rate limiting.",
        ),
        (
            "MLOps",
            "Introduce automated pipelines and model versioning.",
        ),
        (
            "Streaming Inference",
            "Explore real-time transaction processing.",
        ),
        (
            "External Validation",
            "Evaluate generalization using independent datasets.",
        ),
    ]

    for title, description in improvements:

        with st.expander(title):

            st.write(description)

    st.caption(
        "These items are proposed future improvements, "
        "not currently implemented production capabilities."
    )


# ============================================================
# DEVELOPER INFORMATION
# ============================================================

def render_developer_information():

    render_section_header(
        "Developer Information",
        "Project ownership and source code.",
    )

    with st.container(border=True):

        st.subheader(DEVELOPER_NAME)

        st.write("University Student")

        st.write(
            "Project:",
            PROJECT_NAME,
        )

        st.write(
            "Domain:",
            PROJECT_TYPE,
        )

        st.write(
            "Application version:",
            APP_VERSION,
        )

        st.markdown(
            """
            **Technical focus**

            Applied AI, machine learning, data analysis,
            explainable AI and backend development.
            """
        )

        st.link_button(
            "View GitHub Repository",
            GITHUB_URL,
        )

        st.caption(
            "Educational and career portfolio project."
        )


# ============================================================
# MAIN ABOUT PAGE
# ============================================================

def render_about():

    render_page_header(
        "About Project",
        "Explore the architecture, methodology and "
        "technology behind FraudLens-AI.",
        "ℹ️",
    )

    render_project_introduction()

    st.divider()

    render_problem_statement()

    st.divider()

    render_dataset_information()

    st.divider()

    render_system_architecture()

    st.divider()

    render_ml_pipeline()

    st.divider()

    render_technology_stack()

    st.divider()

    render_project_capabilities()

    st.divider()

    try:

        data = fetch_about_data()

    except APIClientError as error:

        render_api_error(error)

        st.info(
            "Project documentation remains available, "
            "but official model results could not be loaded."
        )

    except (ValueError, KeyError, TypeError) as error:

        st.error(
            f"Project data verification failed: {error}"
        )

    else:

        render_project_results(data)

    st.divider()

    render_explainable_ai()

    st.divider()

    render_project_limitations()

    st.divider()

    render_future_improvements()

    st.divider()

    render_developer_information()

    st.divider()

    render_model_notice()


# ============================================================
# AUTOMATED TESTS
# ============================================================

def run_about_tests():

    from copy import deepcopy

    print("=" * 60)

    print("FRAUDLENS-AI ABOUT PROJECT TESTS")

    print("=" * 60)

    passed = 0

    # TEST 1: API data

    data = fetch_about_data()

    assert isinstance(data, dict)

    print("[PASS] Project API data loaded")

    passed += 1

    # TEST 2: Model consistency

    assert validate_about_data(data)

    print("[PASS] Model information validated")

    passed += 1

    # TEST 3: Original dataset counts

    assert (
        DATASET_INFO["original_legitimate"]
        + DATASET_INFO["original_fraud"]
        == DATASET_INFO["original_transactions"]
    )

    print("[PASS] Original dataset counts verified")

    passed += 1

    # TEST 4: Cleaned dataset counts

    assert (
        DATASET_INFO["original_transactions"]
        - DATASET_INFO["duplicate_rows"]
        == DATASET_INFO["cleaned_transactions"]
    )

    assert (
        DATASET_INFO["cleaned_legitimate"]
        + DATASET_INFO["cleaned_fraud"]
        == DATASET_INFO["cleaned_transactions"]
    )

    print("[PASS] Cleaned dataset counts verified")

    passed += 1

    # TEST 5: Dataset splits

    assert (
        DATASET_INFO["training_samples"]
        + DATASET_INFO["validation_samples"]
        + DATASET_INFO["test_samples"]
        == DATASET_INFO["cleaned_transactions"]
    )

    assert (
        DATASET_INFO["test_samples"]
        == data["metrics"]["test_samples"]
    )

    print("[PASS] Dataset split integrity verified")

    passed += 1

    # TEST 6: Technology stack

    assert len(TECHNOLOGY_STACK) == 13

    assert all(
        {"Category", "Technology", "Purpose"}.issubset(item)
        for item in TECHNOLOGY_STACK
    )

    print("[PASS] Technology stack verified")

    passed += 1

    # TEST 7: ML pipeline

    assert len(PIPELINE_STAGES) == 12

    assert all(
        title and description
        for title, description in PIPELINE_STAGES
    )

    print("[PASS] Machine learning pipeline verified")

    passed += 1

    # TEST 8: Developer configuration

    assert DEVELOPER_NAME.strip()

    assert GITHUB_URL.startswith(
        "https://github.com/"
    )

    print("[PASS] Developer configuration verified")

    passed += 1

    # TEST 9: Invalid metric rejection

    invalid_data = deepcopy(data)

    invalid_data["metrics"]["recall"] = 1.5

    try:

        validate_about_data(invalid_data)

    except ValueError:

        print("[PASS] Invalid metric rejected")

        passed += 1

    else:

        raise AssertionError(
            "Invalid metric was not rejected."
        )

    # TEST 10: Model version mismatch

    invalid_data = deepcopy(data)

    invalid_data["metrics"]["model_version"] = (
        "INVALID-VERSION"
    )

    try:

        validate_about_data(invalid_data)

    except ValueError:

        print("[PASS] Model version mismatch rejected")

        passed += 1

    else:

        raise AssertionError(
            "Model version mismatch was not rejected."
        )

    # TEST SUMMARY

    print("=" * 60)

    print(f"Tests passed: {passed}/10")

    print(f"Project: {PROJECT_NAME}")

    print(f"Developer: {DEVELOPER_NAME}")

    print(f"Application version: {APP_VERSION}")

    print(
        f"Final model: "
        f"{data['model_info']['model_name']}"
    )

    print(
        f"Technology stack entries: "
        f"{len(TECHNOLOGY_STACK)}"
    )

    print(
        f"ML pipeline stages: "
        f"{len(PIPELINE_STAGES)}"
    )

    print("ABOUT PROJECT PAGE: READY")

    print("=" * 60)


if __name__ == "__main__":

    run_about_tests()