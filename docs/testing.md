# Testing and Verification

The local project recorded 69 passing automated tests: 52 backend and 17 dashboard tests. The post-cleanup run completed in 14.49 seconds on the development machine; timing varies by environment.

## Reproduce

Regenerate model and report artifacts first, then start the FastAPI server in a separate terminal for dashboard integration tests. From the project root in the activated environment:

```powershell
python -m pip check
python -m pytest tests/test_api.py -v
python -m pytest tests/test_dashboard.py -v
python -m pytest -q
```

## Coverage

Backend tests cover endpoints, schema validation, single and batch predictions, threshold boundaries, repeatability, SHAP additivity, analytics consistency, invalid inputs and model artifact integrity.

Dashboard tests cover startup, backend health, default page, seven page names, rendering all seven views, sequential and reverse navigation, return to overview and rerun behavior.

Manual browser checks and standalone component checks supplement automated tests. Passing tests do not establish production security, load capacity, accessibility compliance or future fraud detection performance. These require separate evaluation.
