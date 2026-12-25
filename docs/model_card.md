# Model Card — FraudLens-AI v1.0.0

## Model and intended use

Random Forest binary classifier for educational fraud screening using 30 numeric features. Not approved for automated banking decisions. The fraud score is uncalibrated.

Selection: minimum 80% validation recall with the lowest false-positive count among eligible candidates. Decision threshold: 0.23978332939253544; score tolerance: 1e-12. Fraud is flagged when score is at least threshold minus tolerance. Single-threaded prediction supports repeatability.

## Held-out evaluation

| Metric | Result |
|---|---:|
| Test transactions | 42,559 |
| Accuracy | 99.9366% |
| Precision | 82.35% |
| Recall | 78.87% |
| F1 | 80.58% |
| ROC AUC | 0.9650 |
| Average precision | 0.7737 |
| True positives | 56 |
| False negatives | 15 |
| False positives | 12 |
| True negatives | 42,476 |

Validation recall was 80.28%; test recall fell below the 80% target. Approximate Wilson 95% intervals: precision 71.64–89.61%, recall 68.03–86.76%.

Detected fraud amount: 6,001.87 of 9,240.67 dataset units (64.95%). This is flagged historical amount, not recovered money.

## Explainability and integrity

TreeExplainer describes model behavior, not causality. V14, V17, V12 and V10 were leading features in the global validation sample. PCA feature meanings are unknown. The model bundle is verified against its evaluation hash and prediction repeatability checks. Regenerate all dependent reports together if rebuilding the bundle.
