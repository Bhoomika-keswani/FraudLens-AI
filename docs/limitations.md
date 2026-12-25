# Limitations and Future Work

FraudLens-AI is an educational prototype, not a production banking system.

## Current limitations

- Historical, highly imbalanced dataset with only 71 fraud examples in the held-out test split.
- Random stratified splitting does not simulate future chronological transactions.
- Test recall of 78.87% misses the 80% validation selection target; 15 fraud transactions were missed and 12 legitimate transactions flagged.
- Uncalibrated model scores and heuristic risk categories are not exact fraud probabilities.
- PCA features lack original business semantics; SHAP is not causal evidence.
- Global SHAP sample contains only two fraud examples, and selected local cases are illustrative.
- Historical flagged amounts are not actual financial savings or recovered funds.
- Full-dataset EDA preceded splitting; cross-validation preprocessing could be improved with fold-specific pipelines.
- No external validation, production authentication, rate limiting, drift monitoring or live banking integration has been established.

## Future work

Evaluate on chronological and external datasets, improve cross-validation pipelines, investigate calibration using separate validation data, and define cost-sensitive objectives with realistic fraud investigation costs. Monitor data and model drift, establish secure deployment and access controls, add operational logging and load testing, and evaluate accessibility. Keep future model selection separate from the existing held-out test set.

Public release should include only reviewed aggregate results and approved visualizations. Verify dataset redistribution terms before sharing row-level artifacts.
