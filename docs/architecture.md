# System Architecture

FraudLens-AI separates offline machine learning from online inference and presentation.

```mermaid
flowchart TD
 A[Historical CSV] --> B[EDA and preprocessing]
 B --> C[Training and validation]
 C --> D[Threshold selection]
 D --> E[Verified model bundle]
 E --> F[FastAPI]
 E --> G[SHAP TreeExplainer]
 G --> F
 H[Held-out evaluation reports] --> F
 F --> I[Streamlit dashboard]
 I --> J[User]
```

## Components

| Directory | Responsibility |
|---|---|
| src/ | Offline training, evaluation and explanations |
| models/ | Model bundle, scaler and configuration |
| reports/ | Generated metrics, predictions and figures |
| api/ | Validated inference, explanations and analytics |
| dashboard/ | Seven interactive views and API client |
| tests/ | Automated backend and dashboard tests |

The API loads the verified bundle at startup and applies the stored scaler to raw Time and Amount. V1–V28 are supplied in their original PCA representation. The classifier uses the stored effective threshold. The dashboard communicates with the backend over HTTP. Historical analytics are not a live transaction feed.

Generated model and report files are excluded from Git and must be recreated locally. Model hashes link evaluation reports to the corresponding bundle. The local architecture does not yet provide production authentication, monitoring or cloud deployment.
