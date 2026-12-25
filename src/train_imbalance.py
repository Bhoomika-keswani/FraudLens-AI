
# ==========================================
# FraudLens-AI
# Phase 5: Class Imbalance Handling
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import time

from pathlib import Path

from sklearn.linear_model import LogisticRegression

from imblearn.over_sampling import (
    RandomOverSampler,
    SMOTE
)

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
print("FRAUDLENS-AI - CLASS IMBALANCE HANDLING")
print("=" * 60)

X_train = pd.read_csv(
    PROCESSED_DIR / "X_train.csv"
)

X_val = pd.read_csv(
    PROCESSED_DIR / "X_val.csv"
)

y_train = pd.read_csv(
    PROCESSED_DIR / "y_train.csv"
)["Class"]

y_val = pd.read_csv(
    PROCESSED_DIR / "y_val.csv"
)["Class"]

print("\nProcessed datasets loaded successfully!")

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)

assert len(X_train) == len(y_train)
assert len(X_val) == len(y_val)
assert X_train.columns.equals(X_val.columns)

assert np.isfinite(X_train.to_numpy()).all()
assert np.isfinite(X_val.to_numpy()).all()

assert set(y_train.unique()) == {0, 1}
assert set(y_val.unique()) == {0, 1}

# Test data remains untouched.


# ==========================================
# 3. Original Class Distribution
# ==========================================

print("\n--- Original Class Distribution ---")

print(y_train.value_counts().sort_index())

original_counts = y_train.value_counts()

print(
    f"Imbalance ratio: "
    f"{original_counts[0] / original_counts[1]:.2f}:1"
)


# ==========================================
# 4. Evaluation Function
# ==========================================

results = []
trained_models = {}
model_outputs = {}
distributions = {}
report_sections = []


def evaluate_model(
    name,
    model,
    training_time=0.0
):

    predictions = model.predict(X_val)

    probabilities = model.predict_proba(
        X_val
    )[:, 1]

    cm = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    metrics = {
        "Model": name,

        "Accuracy": accuracy_score(
            y_val, predictions
        ),

        "Precision": precision_score(
            y_val, predictions, zero_division=0
        ),

        "Recall": recall_score(
            y_val, predictions, zero_division=0
        ),

        "F1 Score": f1_score(
            y_val, predictions, zero_division=0
        ),

        "ROC AUC": roc_auc_score(
            y_val, probabilities
        ),

        "Average Precision": average_precision_score(
            y_val, probabilities
        ),

        "True Negatives": int(tn),
        "False Positives": int(fp),
        "False Negatives": int(fn),
        "True Positives": int(tp),

        "Training Time": training_time
    }

    results.append(metrics)

    trained_models[name] = model

    model_outputs[name] = {
        "predictions": predictions,
        "probabilities": probabilities,
        "confusion_matrix": cm
    }

    print(f"\n--- {name} Results ---")

    for key, value in metrics.items():

        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")

    report = classification_report(
        y_val,
        predictions,
        labels=[0, 1],
        target_names=["Legitimate", "Fraud"],
        zero_division=0
    )

    print("\nClassification Report:")
    print(report)

    report_sections.append(
        f"\n{name}\n"
        f"{'=' * 50}\n"
        f"{report}\n"
        f"Confusion Matrix:\n{cm}\n"
    )

    return metrics


# ==========================================
# 5. Load Original Baseline Model
# ==========================================

print("\n--- Loading Baseline Model ---")

baseline_model = joblib.load(
    MODELS_DIR / "logistic_regression.joblib"
)

distributions["Original"] = (
    y_train.value_counts().sort_index()
)

evaluate_model(
    "Baseline Logistic Regression",
    baseline_model,
    training_time=np.nan
)


# ==========================================
# 6. Class Weighted Logistic Regression
# ==========================================

print("\n--- Training Class Weighted Model ---")

weighted_model = LogisticRegression(
    max_iter=2000,
    solver="lbfgs",
    class_weight="balanced",
    random_state=RANDOM_STATE
)

start_time = time.perf_counter()

weighted_model.fit(
    X_train,
    y_train
)

weighted_time = time.perf_counter() - start_time

print("Class weighted model trained!")

evaluate_model(
    "Class Weighted Logistic Regression",
    weighted_model,
    weighted_time
)

joblib.dump(
    weighted_model,
    MODELS_DIR / "logistic_weighted.joblib"
)


# ==========================================
# 7. Random Oversampling
# ==========================================

print("\n--- Applying Random Oversampling ---")

random_sampler = RandomOverSampler(
    sampling_strategy=0.1,
    random_state=RANDOM_STATE
)

X_ros, y_ros = random_sampler.fit_resample(
    X_train,
    y_train
)

print("Before oversampling:", X_train.shape)
print("After oversampling:", X_ros.shape)

print("\nNew class distribution:")
print(y_ros.value_counts().sort_index())

distributions["Random Oversampling"] = (
    y_ros.value_counts().sort_index()
)

ros_model = LogisticRegression(
    max_iter=2000,
    solver="lbfgs",
    random_state=RANDOM_STATE
)

start_time = time.perf_counter()

ros_model.fit(
    X_ros,
    y_ros
)

ros_time = time.perf_counter() - start_time

evaluate_model(
    "Random Oversampling Logistic Regression",
    ros_model,
    ros_time
)

joblib.dump(
    ros_model,
    MODELS_DIR / "logistic_ros.joblib"
)

del X_ros, y_ros


# ==========================================
# 8. SMOTE
# ==========================================

print("\n--- Applying SMOTE ---")

smote = SMOTE(
    sampling_strategy=0.1,
    random_state=RANDOM_STATE,
    k_neighbors=5
)

X_smote, y_smote = smote.fit_resample(
    X_train,
    y_train
)

print("Before SMOTE:", X_train.shape)
print("After SMOTE:", X_smote.shape)

print("\nNew class distribution:")
print(y_smote.value_counts().sort_index())

distributions["SMOTE"] = (
    y_smote.value_counts().sort_index()
)

smote_model = LogisticRegression(
    max_iter=2000,
    solver="lbfgs",
    random_state=RANDOM_STATE
)

start_time = time.perf_counter()

smote_model.fit(
    X_smote,
    y_smote
)

smote_time = time.perf_counter() - start_time

evaluate_model(
    "SMOTE Logistic Regression",
    smote_model,
    smote_time
)

joblib.dump(
    smote_model,
    MODELS_DIR / "logistic_smote.joblib"
)

del X_smote, y_smote


# ==========================================
# 9. Compare All Models
# ==========================================

comparison = pd.DataFrame(results)

print("\n" + "=" * 60)
print("CLASS IMBALANCE MODEL COMPARISON")
print("=" * 60)

print(
    comparison.to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}"
    )
)

comparison.to_csv(
    REPORTS_DIR / "imbalance_model_comparison.csv",
    index=False
)


# ==========================================
# 10. Class Distribution Visualization
# ==========================================

distribution_df = pd.DataFrame(
    distributions
).T

distribution_df.columns = [
    "Legitimate",
    "Fraud"
]

distribution_df.plot(
    kind="bar",
    figsize=(11, 6),
    color=["steelblue", "crimson"],
    logy=True
)

plt.title("Class Distribution Before and After Resampling")
plt.xlabel("Sampling Technique")
plt.ylabel("Number of Transactions (Log Scale)")
plt.xticks(rotation=15)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "imbalance_class_distribution.png",
    dpi=300
)

plt.close()


# ==========================================
# 11. Confusion Matrix Visualization
# ==========================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(14, 11)
)

for ax, (name, output) in zip(
    axes.flatten(),
    model_outputs.items()
):

    sns.heatmap(
        output["confusion_matrix"],
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Legitimate", "Fraud"],
        yticklabels=["Legitimate", "Fraud"],
        ax=ax
    )

    ax.set_title(name, fontsize=10)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")

fig.suptitle(
    "Class Imbalance - Confusion Matrix Comparison",
    fontsize=15
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "imbalance_confusion_matrices.png",
    dpi=300
)

plt.close()


# ==========================================
# 12. ROC Curve Comparison
# ==========================================

plt.figure(figsize=(10, 7))

for name, output in model_outputs.items():

    probabilities = output["probabilities"]

    fpr, tpr, _ = roc_curve(
        y_val,
        probabilities
    )

    auc = roc_auc_score(
        y_val,
        probabilities
    )

    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"{name} (AUC={auc:.4f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray"
)

plt.title("Class Imbalance - ROC Curve Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(fontsize=8)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "imbalance_roc_curves.png",
    dpi=300
)

plt.close()


# ==========================================
# 13. Precision-Recall Curve Comparison
# ==========================================

plt.figure(figsize=(10, 7))

for name, output in model_outputs.items():

    probabilities = output["probabilities"]

    precision, recall, _ = precision_recall_curve(
        y_val,
        probabilities
    )

    ap = average_precision_score(
        y_val,
        probabilities
    )

    plt.plot(
        recall,
        precision,
        linewidth=2,
        label=f"{name} (AP={ap:.4f})"
    )

plt.axhline(
    y=y_val.mean(),
    linestyle="--",
    color="gray",
    label="No-Skill Baseline"
)

plt.title("Class Imbalance - Precision-Recall Curves")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend(fontsize=8)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "imbalance_pr_curves.png",
    dpi=300
)

plt.close()


# ==========================================
# 14. Performance Comparison
# ==========================================

plot_data = comparison.set_index("Model")[
    [
        "Precision",
        "Recall",
        "F1 Score",
        "ROC AUC",
        "Average Precision"
    ]
]

plot_data.T.plot(
    kind="bar",
    figsize=(13, 7)
)

plt.title("Class Imbalance - Model Performance")
plt.ylabel("Score")
plt.xlabel("Evaluation Metric")
plt.ylim(0, 1.05)
plt.xticks(rotation=15)
plt.legend(fontsize=8)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "imbalance_performance_comparison.png",
    dpi=300
)

plt.close()


# ==========================================
# 15. Fraud Detection Comparison
# ==========================================

fraud_comparison = comparison.set_index(
    "Model"
)[
    ["True Positives", "False Negatives"]
]

fraud_comparison.columns = [
    "Detected Fraud",
    "Missed Fraud"
]

fraud_comparison.plot(
    kind="barh",
    stacked=True,
    figsize=(12, 6),
    color=["seagreen", "crimson"]
)

plt.title("Detected vs Missed Fraud Cases")
plt.xlabel("Number of Fraud Transactions")
plt.ylabel("Model")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "imbalance_fraud_detection.png",
    dpi=300
)

plt.close()


# ==========================================
# 16. Identify Best Candidates
# ==========================================

best_recall = comparison.loc[
    comparison["Recall"].idxmax()
]

best_f1 = comparison.loc[
    comparison["F1 Score"].idxmax()
]

best_ap = comparison.loc[
    comparison["Average Precision"].idxmax()
]

print("\n--- Best Performing Candidates ---")

print(
    f"Highest Recall: {best_recall['Model']}"
    f" ({best_recall['Recall']:.6f})"
)

print(
    f"Highest F1 Score: {best_f1['Model']}"
    f" ({best_f1['F1 Score']:.6f})"
)

print(
    f"Highest Average Precision: {best_ap['Model']}"
    f" ({best_ap['Average Precision']:.6f})"
)

# These are preliminary candidates.
# Final model selection will happen later.


# ==========================================
# 17. Save Validation Predictions
# ==========================================

predictions_df = pd.DataFrame({
    "Actual_Class": y_val.to_numpy()
})

for name, output in model_outputs.items():

    safe_name = name.lower().replace(" ", "_")

    predictions_df[
        f"{safe_name}_prediction"
    ] = output["predictions"]

    predictions_df[
        f"{safe_name}_probability"
    ] = output["probabilities"]

predictions_df.to_csv(
    REPORTS_DIR / "imbalance_validation_predictions.csv",
    index=False
)


# ==========================================
# 18. Save Summary Report
# ==========================================

summary = f"""
FRAUDLENS-AI
CLASS IMBALANCE HANDLING REPORT
==================================================

Training Samples: {len(X_train)}
Validation Samples: {len(X_val)}

Original Fraud Cases: {original_counts[1]}
Original Legitimate Cases: {original_counts[0]}

TECHNIQUES
--------------------------------------------------

1. Original Baseline
2. Class Weighting
3. Random Oversampling
4. SMOTE

Oversampling Ratio: 0.1
Random State: {RANDOM_STATE}
Decision Threshold: 0.5

MODEL COMPARISON
--------------------------------------------------

{comparison.to_string(index=False)}

BEST CANDIDATES
--------------------------------------------------

Highest Recall:
{best_recall['Model']}

Highest F1 Score:
{best_f1['Model']}

Highest Average Precision:
{best_ap['Model']}

CLASSIFICATION REPORTS
--------------------------------------------------

{''.join(report_sections)}

NOTES
--------------------------------------------------

Resampling applied only to training data.
Validation data retains original distribution.
Test data remains untouched.
Training time excludes resampling time.
Baseline training time is not remeasured.
No final model selected yet.
Threshold optimization will be performed later.
Resampled model probabilities may need calibration.

==================================================
"""

(REPORTS_DIR / "imbalance_summary.txt").write_text(
    summary,
    encoding="utf-8"
)


# ==========================================
# 19. Final Output
# ==========================================

print("\n" + "=" * 60)
print("CLASS IMBALANCE HANDLING COMPLETED!")
print("=" * 60)

print("\nModels saved in:")
print(MODELS_DIR)

print("\nReports saved in:")
print(REPORTS_DIR)

print("\nVisualizations saved in:")
print(FIGURES_DIR)

print("\nTotal models evaluated: 4")
print("New models trained: 3")
print("Total visualizations generated: 6")

print("\nNext Phase: Advanced Machine Learning")
