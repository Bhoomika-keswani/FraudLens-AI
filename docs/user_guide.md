# User Guide

## Local setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The original development environment used Python 3.14.3. Obtain the dataset and follow [methodology.md](methodology.md) to regenerate excluded model and report artifacts before starting the application.

In one terminal run:

```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

In another activated terminal run:

```powershell
python -m streamlit run dashboard/app.py
```

Open the Local URL printed by Streamlit in your browser (normally http://127.0.0.1:8501). Keep both processes running.

## Dashboard pages

| Page | Function |
|---|---|
| Overview | System status and summary |
| Fraud Detection | Single transaction screening |
| Batch Analysis | CSV transaction screening |
| Explainable AI | SHAP feature contributions |
| Financial Analytics | Historical detected and missed fraud amounts |
| Model Performance | Metrics, curves and validation comparison |
| About Project | Project context and limitations |

Use original Time, Amount and V1–V28 values, not already scaled data. Batch CSV uploads must contain the required features; API batches are limited to 1,000 rows. Do not upload sensitive real banking records. Scores are not calibrated probabilities.

If the dashboard cannot connect, check `/health`, verify the backend port and confirm generated artifacts exist. Stop servers with Ctrl+C in their respective terminals.
