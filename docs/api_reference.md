# API Reference

Start the backend from the project root:

```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Interactive schema: http://127.0.0.1:8000/docs (Swagger), `/redoc` and `/openapi.json`.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | / | Welcome |
| GET | /health | Service readiness |
| GET | /model/info | Model configuration |
| GET | /model/metrics | Held-out metrics |
| POST | /predict | Single prediction |
| POST | /predict/batch | Batch prediction |
| POST | /explain | Local SHAP explanation |
| GET | /analytics/summary | Historical financial analytics |
| GET | /analytics/features?top_n=15 | Global SHAP importance |

## Example request

```python
import requests
transaction = {"Time": 3600.0, "Amount": 150.0,
               **{f"V{i}": 0.0 for i in range(1, 29)}}
base = "http://127.0.0.1:8000"
r = requests.post(base + "/predict", json=transaction, timeout=30)
r.raise_for_status()
print(r.json())
```

This is synthetic input, not a real transaction. Optional transaction_id is accepted. Time and Amount must be nonnegative, all features finite numeric values. Unknown fields are rejected. Batch requests use `{"transactions": [...]}` with 1–1,000 transactions. Explanation requests use `{"transaction": {...}, "top_n": 10}` with top_n from 1–30.

Predictions include label, score, threshold, risk level and processing time. Risk levels are heuristic. Explanation responses include SHAP contributions and additivity verification. Invalid schema inputs return 422; service validation may return 400, unavailable services 503, unexpected failures 500. The API is local and unauthenticated; do not expose it publicly without security controls.
