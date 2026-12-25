
# FraudLens-AI

### Intelligent Credit Card Fraud Detection & Explainable AI

![Python](https://img.shields.io/badge/Python-3.14-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-orange)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-red)
![Explainable AI](https://img.shields.io/badge/Explainable%20AI-SHAP-purple)
![Tests](https://img.shields.io/badge/Tests-69%20Passed-brightgreen)
![Version](https://img.shields.io/badge/Version-1.0.0-blue)

## Project Overview

FraudLens-AI is an end-to-end machine learning system designed to detect potentially fraudulent credit card transactions, explain model predictions, and provide interactive financial and model performance analytics.

The project addresses the challenges of highly imbalanced financial transaction data through systematic machine learning experimentation, threshold optimization, explainable AI, REST API development, and interactive dashboard engineering.

FraudLens-AI is an educational research prototype and portfolio project, not a production banking system.

## Key Features

- Credit card fraud detection using machine learning
- Single transaction prediction
- Batch transaction analysis
- Fraud score and risk level visualization
- Class imbalance handling
- Hyperparameter optimization
- Decision threshold optimization
- Global and local SHAP explanations
- Financial impact analysis
- Interactive model performance monitoring
- REST API with automatic Swagger documentation
- Seven-page interactive dashboard
- Automated backend and dashboard testing
- Model artifact integrity verification

## Project Highlights

| Component | Achievement |
|---|---:|
| Original transactions | 284,807 |
| Original fraudulent transactions | 492 |
| Transactions after deduplication | 283,726 |
| Input features | 30 |
| Machine learning configurations compared | 10 |
| Additional dummy reference model | 1 |
| Research visualizations generated | 58 |
| REST API endpoints | 9 |
| Dashboard pages | 7 |
| Automated tests passed | 69 |
| Final model | Random Forest |
| Model version | 1.0.0 |

## Problem Statement

Credit card fraud detection is a challenging machine learning problem because fraudulent transactions represent only a small fraction of all financial transactions.

In the original dataset, approximately 0.173% of transactions are fraudulent.

A model that predicts every transaction as legitimate can therefore achieve high accuracy while failing to detect fraud.

FraudLens-AI evaluates fraud detection performance using precision, recall, F1-score, ROC-AUC, Average Precision, false alerts, and missed fraudulent transactions rather than relying on accuracy alone.

## System Architecture

```mermaid
flowchart TD
    A[Credit Card Transaction Dataset] --> B[Exploratory Data Analysis]
    B --> C[Data Preprocessing]
    C --> D[Train Validation Test Split]
    D --> E[Machine Learning Experiments]
    E --> F[Hyperparameter Optimization]
    F --> G[Decision Threshold Optimization]
    G --> H[Final Random Forest Model]
    H --> I[Held-out Test Evaluation]
    H --> J[SHAP Explainability]
    H --> K[FastAPI Backend]
    I --> K
    J --> K
    K --> L[Streamlit Dashboard]
    L --> M[Fraud Detection]
    L --> N[Batch Analysis]
    L --> O[Explainable AI]
    L --> P[Financial Analytics]
    L --> Q[Model Performance]
```

## Dataset

The project uses a historical credit card fraud detection dataset containing anonymized transaction features.

| Feature | Description |
|---|---|
| Time | Seconds elapsed since the first recorded transaction |
| V1-V28 | Anonymized PCA-transformed features |
| Amount | Original transaction amount |
| Class | Binary target variable |

### Target Classes

- 0: Legitimate transaction
- 1: Fraudulent transaction

### Data Preparation

- Missing value inspection
- Duplicate transaction removal
- Feature validation
- Stratified train-validation-test splitting
- Robust scaling of Time and Amount
- Training-only resampling experiments

### Dataset Split

| Dataset | Transactions | Fraud Cases |
|---|---:|---:|
| Training | 198,608 | 331 |
| Validation | 42,559 | 71 |
| Testing | 42,559 | 71 |
| Total | 283,726 | 473 |

The test dataset was reserved for final model evaluation and was not used for threshold selection or model tuning.

## Machine Learning Methodology

The following approaches were investigated:

- Dummy Classifier reference baseline
- Logistic Regression
- Class-weighted Logistic Regression
- Random Oversampling with Logistic Regression
- SMOTE with Logistic Regression
- Random Forest
- Class-weighted Random Forest
- XGBoost
- Class-weighted XGBoost
- Hyperparameter-tuned Random Forest
- Hyperparameter-tuned XGBoost

Hyperparameter optimization was performed using RandomizedSearchCV and stratified cross-validation.

Decision threshold optimization was conducted using validation data.

## Final Model

| Property | Value |
|---|---|
| Algorithm | Random Forest |
| Model version | 1.0.0 |
| Selection strategy | Minimum 80% validation recall |
| Decision threshold | 0.2397833294 |
| Number of input features | 30 |
| Preprocessing | RobustScaler for Time and Amount |
| Explainability | SHAP TreeExplainer |
| Score calibration | Not calibrated |

The final model was selected to achieve at least 80% recall on the validation dataset while minimizing false-positive alerts among eligible model-threshold combinations.

## Final Model Performance

The following results were obtained on the held-out test dataset containing 42,559 transactions.

| Metric | Test Result |
|---|---:|
| Accuracy | 99.9366% |
| Precision | 82.35% |
| Recall | 78.87% |
| F1-score | 80.58% |
| F2-score | 79.55% |
| ROC-AUC | 0.9650 |
| Average Precision | 0.7737 |
| Specificity | 99.9718% |
| Balanced Accuracy | 89.42% |

### Confusion Matrix

| Actual / Predicted | Legitimate | Fraud |
|---|---:|---:|
| Legitimate | 42,476 | 12 |
| Fraud | 15 | 56 |

The model successfully detected 56 of 71 fraudulent transactions while generating 12 false-positive alerts.

The validation recall was 80.28%, while the held-out test recall was 78.87%. The original 80% recall target was therefore not achieved on the test dataset.

The model and decision threshold were not modified after final test evaluation.

## Financial Impact Analysis

| Metric | Amount |
|---|---:|
| Total fraudulent transaction amount | 9,240.67 |
| Detected fraudulent amount | 6,001.87 |
| Missed fraudulent amount | 3,238.80 |
| False-alert transaction amount | 1,555.18 |
| Fraud amount detection rate | 64.95% |

Amounts are expressed in the original dataset's monetary units.

Detected fraudulent amounts represent historical transactions flagged by the model, not confirmed recovered money or actual prevented financial losses.

## Explainable AI

FraudLens-AI uses SHAP TreeExplainer to improve the transparency of machine learning predictions.

Explainability capabilities include:

- Global feature importance
- Local transaction explanations
- SHAP feature contributions
- Beeswarm visualizations
- Dependence plots
- Waterfall explanations
- False-positive investigation
- False-negative investigation
- SHAP additivity verification

The leading global features in the sampled validation analysis were V14, V17, V12, V10, and V1.

SHAP explains model behavior rather than establishing the real-world cause of fraud.

## Interactive Dashboard

The Streamlit dashboard contains seven integrated pages.

| Page | Functionality |
|---|---|
| Overview | Project summary and key performance indicators |
| Fraud Detection | Individual transaction prediction |
| Batch Analysis | CSV-based batch transaction analysis |
| Explainable AI | Global and local model explanations |
| Financial Analytics | Historical fraud amount analysis |
| Model Performance | Evaluation metrics and performance curves |
| About Project | Architecture, methodology and project information |

The dashboard communicates with the FastAPI backend rather than directly performing model inference.

## REST API

The FastAPI backend provides the following endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API welcome information |
| GET | `/health` | System readiness and health |
| GET | `/model/info` | Model configuration |
| GET | `/model/metrics` | Official test metrics |
| POST | `/predict` | Single transaction prediction |
| POST | `/predict/batch` | Batch transaction prediction |
| POST | `/explain` | SHAP transaction explanation |
| GET | `/analytics/summary` | Financial analytics |
| GET | `/analytics/features` | Global feature importance |

The API supports strict input validation, structured responses, model integrity checks, and batch prediction for up to 1,000 transactions per request.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Imbalance Handling | Imbalanced-learn |
| Explainable AI | SHAP |
| Research Visualization | Matplotlib, Seaborn |
| Interactive Visualization | Plotly |
| Backend | FastAPI, Pydantic, Uvicorn |
| Frontend | Streamlit |
| API Communication | Requests |
| Testing | Pytest, Streamlit AppTest |
| Model Serialization | Joblib |
| Version Control | Git, GitHub |
| Development Environment | Visual Studio Code |

## Project Structure

```text
FraudLens-AI/
|
|-- .streamlit/
|   `-- config.toml
|
|-- api/
|   |-- main.py
|   |-- schemas.py
|   |-- model_service.py
|   |-- explanation_service.py
|   `-- analytics_service.py
|
|-- dashboard/
|   |-- app.py
|   |-- config.py
|   |-- api_client.py
|   |-- components.py
|   |-- charts.py
|   |-- utils.py
|   `-- views/
|
|-- data/
|   |-- raw/
|   `-- processed/
|
|-- models/
|-- reports/
|   `-- figures/
|
|-- src/
|   |-- eda.py
|   |-- preprocessing.py
|   |-- train_baseline.py
|   |-- train_imbalance.py
|   |-- train_advanced.py
|   |-- tune_models.py
|   |-- optimize_threshold.py
|   |-- select_final_model.py
|   |-- evaluate_final_model.py
|   `-- explain_model.py
|
|-- tests/
|   |-- test_api.py
|   `-- test_dashboard.py
|
|-- docs/
|-- .gitignore
|-- requirements.txt
`-- README.md
```

Generated datasets, trained model artifacts, and original research reports are maintained locally and are excluded from Git tracking.

## Installation and Setup

### 1. Clone the Repository

```powershell
git clone https://github.com/Bhoomika-keswani/FraudLens-AI.git
cd FraudLens-AI
```

### 2. Create a Virtual Environment

```powershell
python -m venv .venv
```

### 3. Activate the Virtual Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

### 5. Prepare the Dataset

Obtain the original credit card fraud dataset from its authorized distribution source.

Place the dataset at:

```text
data/raw/creditcard.csv
```

The dataset is not redistributed with this repository.

### 6. Generate Model and Research Artifacts

Run the machine learning pipeline in the following order:

```powershell
python src/eda.py
python src/preprocessing.py
python src/train_baseline.py
python src/train_imbalance.py
python src/train_advanced.py
python src/tune_models.py
python src/optimize_threshold.py
python src/select_final_model.py
python src/evaluate_final_model.py
python src/explain_model.py
```

Training time depends on the available hardware.

The generated model bundle and research artifacts are required by the backend. Exact reproducibility may depend on package versions, hardware, and numerical behavior.

## Running the Application

### Start the FastAPI Backend

In the first terminal:

```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

API documentation:

- Swagger UI: http://127.0.0.1:8000/docs
- ReDoc: http://127.0.0.1:8000/redoc
- Health Check: http://127.0.0.1:8000/health

### Start the Streamlit Dashboard

In a second terminal with the virtual environment activated:

```powershell
python -m streamlit run dashboard/app.py
```

Open the dashboard URL displayed in the terminal.

Default URL:

http://127.0.0.1:8501

Both the backend and dashboard must remain running for full application functionality.

## Automated Testing

FraudLens-AI includes automated tests for backend functionality and dashboard integration.

| Test Suite | Passed |
|---|---:|
| Backend API Tests | 52 |
| Dashboard Integration Tests | 17 |
| Total | 69 |

Testing covers:

- API endpoint functionality
- Model prediction consistency
- Input validation
- Batch prediction
- SHAP explanation verification
- Analytics consistency
- Model artifact integrity
- Dashboard startup
- Page rendering
- Navigation and rerun behavior

With the backend running and all required artifacts generated, execute:

```powershell
python -m pytest -v
```

Expected result for the verified development environment:

```text
69 passed
```

## Documentation

Additional project documentation:

- [System Architecture](docs/architecture.md)
- [Dataset Documentation](docs/dataset.md)
- [Machine Learning Methodology](docs/methodology.md)
- [Model Card](docs/model_card.md)
- [API Reference](docs/api_reference.md)
- [User Guide](docs/user_guide.md)
- [Testing Documentation](docs/testing.md)
- [Limitations and Future Work](docs/limitations.md)

## Limitations

- The dataset represents historical transactions rather than live banking activity.
- Fraudulent transactions are highly underrepresented.
- The held-out test dataset contains only 71 fraud cases.
- The data split is stratified rather than chronological.
- Model scores are not calibrated probabilities.
- Anonymized PCA features limit business-level interpretation.
- SHAP explanations do not establish causality.
- Fraud patterns may change over time.
- Production security and external validation have not been implemented.

## Future Enhancements

- Probability calibration
- Cost-sensitive fraud detection
- Temporal model validation
- Real-time transaction streaming
- Model drift detection
- Automated retraining pipelines
- Authentication and authorization
- Database integration
- Docker containerization
- CI/CD automation
- Cloud deployment
- Production monitoring

## Developer

**Bhoomika**

Project interests:

- Applied Artificial Intelligence
- Machine Learning Engineering
- Explainable AI
- Data Analytics
- Backend Development
- AI Application Development

GitHub: [Bhoomika-keswani](https://github.com/Bhoomika-keswani)

## Disclaimer

FraudLens-AI is an educational machine learning prototype developed for research, learning, and portfolio demonstration.

It is not intended to replace professional fraud investigation, banking security systems, or financial decision-making processes.

## Project Status

- Machine Learning Pipeline: Completed
- Final Model Evaluation: Completed
- Explainable AI: Completed
- FastAPI Backend: Completed
- Streamlit Dashboard: Completed
- Automated Testing: Completed
- Professional Documentation: In Progress
- Public Repository Preparation: In Progress
- Cloud Deployment: Planned


## Live Demo

[Launch FraudLens-AI Dashboard](https://fraudlens-ai-mqcqbsshbjss5gqpud7syo.streamlit.app/)
