
# ==========================================
# FraudLens-AI
# Baseline Machine Learning
# Logistic Regression
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import time

from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve
)


# ==========================================
# 1. Project Paths
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

sns.set_theme(style="whitegrid")


# ==========================================
# 2. Load Processed Data
# ==========================================

print("=" * 60)
print("FRAUDLENS-AI - BASELINE MACHINE LEARNING")
print("=" * 60)

X_train = pd.read_csv(PROCESSED_DIR / "X_train.csv")
X_val = pd.read_csv(PROCESSED_DIR / "X_val.csv")

y_train = pd.read_csv(
    PROCESSED_DIR / "y_train.csv"
)["Class"]

y_val = pd.read_csv(
    PROCESSED_DIR / "y_val.csv"
)["Class"]

print("\nProcessed datasets loaded successfully!")

print("Training features:", X_train.shape)
print("Training labels:", y_train.shape)

print("Validation features:", X_val.shape)
print("Validation labels:", y_val.shape)

# Keep the test dataset untouched
# until final model selection.


# ==========================================
# 3. Validate Training Data
# ==========================================

print("\n--- Data Validation ---")

assert len(X_train) == len(y_train)
assert len(X_val) == len(y_val)

assert X_train.columns.tolist() == X_val.columns.tolist()

assert np.isfinite(X_train.to_numpy()).all()
assert np.isfinite(X_val.to_numpy()).all()

assert set(y_train.unique()) == {0, 1}
assert set(y_val.unique()) == {0, 1}

print("Training and validation data verified!")


# ==========================================
# 4. Train Dummy Classifier
# ==========================================

print("\n--- Training Dummy Classifier ---")

dummy_model = DummyClassifier(
    strategy="most_frequent"
)

dummy_model.fit(X_train, y_train)

dummy_predictions = dummy_model.predict(X_val)

dummy_probabilities = dummy_model.predict_proba(
    X_val
)[:, 1]

print("Dummy Classifier trained successfully!")


# ==========================================
# 5. Train Logistic Regression
# ==========================================

print("\n--- Training Logistic Regression ---")

model = LogisticRegression(
    max_iter=2000,
    solver="lbfgs",
    random_state=RANDOM_STATE,
    class_weight=None
)

start_time = time.perf_counter()

model.fit(X_train, y_train)

training_time = time.perf_counter() - start_time

print("Logistic Regression trained successfully!")

print(f"Training time: {training_time:.4f} seconds")

print("Training iterations:", model.n_iter_[0])


# ==========================================
# 6. Generate Predictions
# ==========================================

print("\n--- Generating Predictions ---")

y_pred = model.predict(X_val)

y_prob = model.predict_proba(X_val)[:, 1]

print("Predictions generated successfully!")

print("\nFirst 10 predicted classes:")

print(y_pred[:10])

print("\nFirst 10 fraud probabilities:")

print(np.round(y_prob[:10], 6))


# ==========================================
# 7. Model Evaluation Function
# ==========================================

def evaluate_model(name, actual, predicted, probabilities):

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    ).ravel()

    results = {
        "Model": name,

        "Accuracy": accuracy_score(
            actual, predicted
        ),

        "Precision": precision_score(
            actual, predicted, zero_division=0
        ),

        "Recall": recall_score(
            actual, predicted, zero_division=0
        ),

        "F1 Score": f1_score(
            actual, predicted, zero_division=0
        ),

        "ROC AUC": roc_auc_score(
            actual, probabilities
        ),

        "Average Precision": average_precision_score(
            actual, probabilities
        ),

        "True Negatives": int(tn),
        "False Positives": int(fp),
        "False Negatives": int(fn),
        "True Positives": int(tp)
    }

    return results


# ==========================================
# 8. Evaluate Both Models
# ==========================================

dummy_results = evaluate_model(
    "Dummy Classifier",
    y_val,
    dummy_predictions,
    dummy_probabilities
)

logistic_results = evaluate_model(
    "Logistic Regression",
    y_val,
    y_pred,
    y_prob
)

comparison = pd.DataFrame([
    dummy_results,
    logistic_results
])

print("\n--- Model Performance Comparison ---")

print(
    comparison.to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}"
    )
)


# ==========================================
# 9. Logistic Regression Metrics
# ==========================================

print("\n--- Logistic Regression Metrics ---")

for metric, value in logistic_results.items():

    if isinstance(value, float):
        print(f"{metric}: {value:.6f}")
    else:
        print(f"{metric}: {value}")


# ==========================================
# 10. Classification Report
# ==========================================

print("\n--- Classification Report ---")

class_report = classification_report(
    y_val,
    y_pred,
    labels=[0, 1],
    target_names=["Legitimate", "Fraud"],
    zero_division=0
)

print(class_report)


# ==========================================
# 11. Confusion Matrix
# ==========================================

cm = confusion_matrix(
    y_val,
    y_pred,
    labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()

print("\n--- Confusion Matrix ---")

print(cm)

print("\nCorrect legitimate predictions:", tn)
print("Legitimate flagged as fraud:", fp)
print("Fraud cases missed:", fn)
print("Fraud cases detected:", tp)


# ==========================================
# 12. Confusion Matrix Visualization
# ==========================================

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Legitimate", "Fraud"],
    yticklabels=["Legitimate", "Fraud"]
)

plt.title("Logistic Regression - Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "baseline_confusion_matrix.png",
    dpi=300
)

plt.close()


# ==========================================
# 13. ROC Curve
# ==========================================

fpr, tpr, _ = roc_curve(y_val, y_prob)

roc_auc = logistic_results["ROC AUC"]

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    linewidth=2,
    label=f"Logistic Regression (AUC = {roc_auc:.4f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray",
    label="Random Classifier"
)

plt.title("Baseline Model - ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "baseline_roc_curve.png",
    dpi=300
)

plt.close()


# ==========================================
# 14. Precision-Recall Curve
# ==========================================

precision, recall, _ = precision_recall_curve(
    y_val,
    y_prob
)

ap = logistic_results["Average Precision"]

plt.figure(figsize=(8, 6))

plt.plot(
    recall,
    precision,
    linewidth=2,
    label=f"Logistic Regression (AP = {ap:.4f})"
)

plt.axhline(
    y=y_val.mean(),
    linestyle="--",
    color="gray",
    label="No-Skill Baseline"
)

plt.title("Baseline Model - Precision-Recall Curve")
plt.xlabel("Recall")
plt.ylabel("Precision")

plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "baseline_precision_recall_curve.png",
    dpi=300
)

plt.close()


# ==========================================
# 15. Model Comparison Visualization
# ==========================================

metrics_to_plot = [
    "Precision",
    "Recall",
    "F1 Score",
    "ROC AUC",
    "Average Precision"
]

comparison_plot = comparison.set_index(
    "Model"
)[metrics_to_plot]

comparison_plot.T.plot(
    kind="bar",
    figsize=(11, 6),
    color=["gray", "royalblue"]
)

plt.title("Dummy Classifier vs Logistic Regression")
plt.ylabel("Score")
plt.xlabel("Evaluation Metric")

plt.ylim(0, 1.05)
plt.xticks(rotation=20)

plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "baseline_model_comparison.png",
    dpi=300
)

plt.close()


# ==========================================
# 16. Logistic Regression Coefficients
# ==========================================

coefficients = pd.DataFrame({
    "Feature": X_train.columns,
    "Coefficient": model.coef_[0]
})

coefficients["Absolute Coefficient"] = (
    coefficients["Coefficient"].abs()
)

coefficients = coefficients.sort_values(
    "Absolute Coefficient",
    ascending=False
)

print("\n--- Top 10 Model Coefficients ---")

print(
    coefficients.head(10).to_string(index=False)
)

top_features = coefficients.head(15).sort_values(
    "Coefficient"
)

plt.figure(figsize=(10, 7))

colors = [
    "crimson" if value < 0 else "royalblue"
    for value in top_features["Coefficient"]
]

plt.barh(
    top_features["Feature"],
    top_features["Coefficient"],
    color=colors
)

plt.axvline(0, color="black", linewidth=1)

plt.title("Logistic Regression - Top 15 Coefficients")
plt.xlabel("Model Coefficient")
plt.ylabel("Feature")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "baseline_feature_coefficients.png",
    dpi=300
)

plt.close()


# ==========================================
# 17. Save Trained Models
# ==========================================

joblib.dump(
    model,
    MODELS_DIR / "logistic_regression.joblib"
)

joblib.dump(
    dummy_model,
    MODELS_DIR / "dummy_classifier.joblib"
)

print("\nTrained models saved successfully!")


# ==========================================
# 18. Save Evaluation Reports
# ==========================================

comparison.to_csv(
    REPORTS_DIR / "baseline_model_comparison.csv",
    index=False
)

coefficients.to_csv(
    REPORTS_DIR / "baseline_feature_coefficients.csv",
    index=False
)

predictions = pd.DataFrame({
    "Actual_Class": y_val.to_numpy(),
    "Predicted_Class": y_pred,
    "Fraud_Probability": y_prob
})

predictions.to_csv(
    REPORTS_DIR / "baseline_validation_predictions.csv",
    index=False
)

report = f"""
FRAUDLENS-AI
BASELINE MACHINE LEARNING REPORT
========================================

Model: Logistic Regression
Solver: lbfgs
Class Weight: None
Decision Threshold: 0.5

Training Samples: {len(X_train)}
Validation Samples: {len(X_val)}

Training Time: {training_time:.4f} seconds

PERFORMANCE METRICS
----------------------------------------

Accuracy: {logistic_results['Accuracy']:.6f}
Precision: {logistic_results['Precision']:.6f}
Recall: {logistic_results['Recall']:.6f}
F1 Score: {logistic_results['F1 Score']:.6f}
ROC AUC: {logistic_results['ROC AUC']:.6f}
Average Precision: {logistic_results['Average Precision']:.6f}

CONFUSION MATRIX
----------------------------------------

True Negatives: {tn}
False Positives: {fp}
False Negatives: {fn}
True Positives: {tp}

CLASSIFICATION REPORT
----------------------------------------

{class_report}

NOTES
----------------------------------------

No class weighting applied.
No oversampling applied.
Evaluation performed on validation data.
Final test dataset remains untouched.

========================================
"""

(REPORTS_DIR / "baseline_summary.txt").write_text(
    report,
    encoding="utf-8"
)


# ==========================================
# 19. Final Output
# ==========================================

print("\n" + "=" * 60)
print("BASELINE MACHINE LEARNING COMPLETED!")
print("=" * 60)

print("\nModels saved in:")
print(MODELS_DIR)

print("\nReports saved in:")
print(REPORTS_DIR)

print("\nVisualizations saved in:")
print(FIGURES_DIR)

print("\nTotal models trained: 2")
print("Total visualizations generated: 5")

print("\nNext Phase: Class Imbalance Handling")
