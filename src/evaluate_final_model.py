
# ==========================================
# FraudLens-AI
# Phase 10: Final Unseen Test Evaluation
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json
import time
import hashlib

from pathlib import Path
from datetime import datetime, timezone

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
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

MODELS_DIR = BASE_DIR / "models"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

REPORTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)

sns.set_theme(style="whitegrid")


print("=" * 60)
print("FRAUDLENS-AI - FINAL UNSEEN TEST EVALUATION")
print("=" * 60)


# ==========================================
# 2. Load Verified Deployment Bundle
# ==========================================

bundle_path = (
    MODELS_DIR /
    "fraudlens_model_bundle.joblib"
)

if not bundle_path.exists():

    raise FileNotFoundError(
        "Final model bundle not found."
    )

bundle_hash = hashlib.sha256(
    bundle_path.read_bytes()
).hexdigest()

bundle = joblib.load(bundle_path)

model = bundle["model"]

scaler = bundle["scaler"]

threshold = float(
    bundle["threshold"]
)

score_tolerance = float(
    bundle["score_tolerance"]
)

feature_names = list(
    bundle["feature_names"]
)

scaled_columns = list(
    bundle["scaled_columns"]
)

configuration = bundle["configuration"]

model_name = configuration["model_name"]

model_version = configuration["model_version"]

validation_metrics = configuration[
    "validation_metrics"
]

effective_threshold = (
    threshold - score_tolerance
)

print("\nFinal model bundle loaded!")

print("Model:", model_name)

print("Model version:", model_version)

print("Decision threshold:", repr(threshold))

print("Score tolerance:", score_tolerance)

print(
    "Effective threshold:",
    repr(effective_threshold)
)

print(
    "Prediction threads:",
    model.get_params().get("n_jobs")
)

print("\nModel SHA-256:")

print(bundle_hash)


# ==========================================
# 3. Verify Locked Model Configuration
# ==========================================

assert list(model.classes_) == [0, 1]

assert model.n_features_in_ == len(
    feature_names
)

assert 0 <= threshold <= 1

assert 0 <= score_tolerance <= 1e-10

assert threshold == configuration[
    "decision_threshold"
]

assert score_tolerance == configuration[
    "score_tolerance"
]

assert effective_threshold == configuration[
    "effective_threshold"
]

assert model.get_params().get("n_jobs") == 1

assert list(model.feature_names_in_) == (
    feature_names
)

assert list(scaler.feature_names_in_) == (
    scaled_columns
)

with open(

    REPORTS_DIR /
    "model_bundle_verification.json",

    "r",

    encoding="utf-8"

) as file:

    verification = json.load(file)

assert verification[
    "verification_status"
] == "PASSED"

assert verification[
    "prediction_mismatches"
] == 0

assert verification[
    "decision_threshold"
] == threshold

assert verification[
    "score_tolerance"
] == score_tolerance

assert verification[
    "model_version"
] == model_version

print("\nLocked model configuration verified!")

print("No model retraining will be performed.")

print("No threshold optimization will be performed.")


# ==========================================
# 4. Load Unseen Test Dataset
# ==========================================

X_test = pd.read_csv(

    PROCESSED_DIR /
    "X_test.csv"
)

y_test = pd.read_csv(

    PROCESSED_DIR /
    "y_test.csv"

)["Class"]

assert len(X_test) == len(y_test)

assert list(X_test.columns) == feature_names

assert np.isfinite(
    X_test.to_numpy()
).all()

assert set(y_test.unique()) == {0, 1}

print("\nUnseen test dataset loaded!")

print("Test shape:", X_test.shape)

print("Number of features:", X_test.shape[1])

print("Data validation passed!")

# Test data is already preprocessed.
# Do not apply RobustScaler again.


# ==========================================
# 5. Test Dataset Distribution
# ==========================================

total_transactions = len(y_test)

legitimate_transactions = int(
    (y_test == 0).sum()
)

fraud_transactions = int(
    (y_test == 1).sum()
)

fraud_percentage = (
    fraud_transactions /
    total_transactions
) * 100

print("\n--- Test Dataset Distribution ---")

print(
    "Total transactions:",
    total_transactions
)

print(
    "Legitimate transactions:",
    legitimate_transactions
)

print(
    "Fraudulent transactions:",
    fraud_transactions
)

print(
    f"Fraud percentage: "
    f"{fraud_percentage:.6f}%"
)


# ==========================================
# 6. Generate Unseen Test Predictions
# ==========================================

print("\nGenerating unseen test predictions...")

start_time = time.perf_counter()

fraud_scores = model.predict_proba(
    X_test
)[:, 1].astype(np.float64)

predictions = (

    fraud_scores >= effective_threshold

).astype(int)

prediction_time = (
    time.perf_counter() - start_time
)

assert np.isfinite(fraud_scores).all()

assert (
    (fraud_scores >= 0) &
    (fraud_scores <= 1)
).all()

assert len(predictions) == len(y_test)

print("Test predictions generated!")

print(
    f"Batch prediction time: "
    f"{prediction_time:.6f} seconds"
)


# ==========================================
# 7. Confusion Matrix
# ==========================================

cm = confusion_matrix(

    y_test,

    predictions,

    labels=[0, 1]
)

tn, fp, fn, tp = [

    int(value)

    for value in cm.ravel()
]

print("\n" + "=" * 60)
print("FINAL TEST CONFUSION MATRIX")
print("=" * 60)

print(cm)

print("\nTrue Negatives:", tn)

print("False Positives:", fp)

print("False Negatives:", fn)

print("True Positives:", tp)


# ==========================================
# 8. Calculate Final Test Metrics
# ==========================================

specificity = tn / (tn + fp)

false_positive_rate = fp / (fp + tn)

false_negative_rate = fn / (fn + tp)

alert_rate = (
    (tp + fp) /
    total_transactions
)

balanced_accuracy = (

    tp / (tp + fn) +

    specificity

) / 2

metrics = {

    "accuracy": float(

        accuracy_score(
            y_test,
            predictions
        )
    ),

    "precision": float(

        precision_score(
            y_test,
            predictions,
            zero_division=0
        )
    ),

    "recall": float(

        recall_score(
            y_test,
            predictions,
            zero_division=0
        )
    ),

    "f1_score": float(

        f1_score(
            y_test,
            predictions,
            zero_division=0
        )
    ),

    "f2_score": float(

        fbeta_score(
            y_test,
            predictions,
            beta=2,
            zero_division=0
        )
    ),

    "roc_auc": float(

        roc_auc_score(
            y_test,
            fraud_scores
        )
    ),

    "average_precision": float(

        average_precision_score(
            y_test,
            fraud_scores
        )
    ),

    "specificity": float(
        specificity
    ),

    "balanced_accuracy": float(
        balanced_accuracy
    ),

    "false_positive_rate": float(
        false_positive_rate
    ),

    "false_negative_rate": float(
        false_negative_rate
    ),

    "alert_rate": float(
        alert_rate
    ),

    "true_negatives": tn,

    "false_positives": fp,

    "false_negatives": fn,

    "true_positives": tp,

    "test_samples": total_transactions
}

print("\n" + "=" * 60)
print("FINAL UNSEEN TEST PERFORMANCE")
print("=" * 60)

for key, value in metrics.items():

    if isinstance(value, float):

        print(
            f"{key}: {value:.6f}"
        )

    else:

        print(f"{key}: {value}")


# ==========================================
# 9. Classification Report
# ==========================================

report = classification_report(

    y_test,

    predictions,

    labels=[0, 1],

    target_names=[
        "Legitimate",
        "Fraud"
    ],

    digits=6,

    zero_division=0
)

print("\n--- Classification Report ---")

print(report)


# ==========================================
# 10. Confidence Intervals
# ==========================================

def wilson_interval(successes, total):

    if total == 0:

        return None, None

    z = 1.959963984540054

    proportion = successes / total

    denominator = (
        1 + z ** 2 / total
    )

    center = (

        proportion +
        z ** 2 / (2 * total)

    ) / denominator

    margin = (

        z * np.sqrt(

            proportion *
            (1 - proportion) / total

            + z ** 2 /
            (4 * total ** 2)
        )

    ) / denominator

    lower = max(
        0.0,
        center - margin
    )

    upper = min(
        1.0,
        center + margin
    )

    return float(lower), float(upper)


precision_ci = wilson_interval(
    tp,
    tp + fp
)

recall_ci = wilson_interval(
    tp,
    tp + fn
)

confidence_intervals = {

    "confidence_level": 0.95,

    "method": "Wilson score interval",

    "precision": {

        "lower": precision_ci[0],

        "upper": precision_ci[1]
    },

    "recall": {

        "lower": recall_ci[0],

        "upper": recall_ci[1]
    }
}

print("\n--- 95% Confidence Intervals ---")

if precision_ci[0] is not None:

    print(

        f"Precision: "
        f"{precision_ci[0] * 100:.2f}% "
        f"to "
        f"{precision_ci[1] * 100:.2f}%"
    )

else:

    print("Precision interval: undefined")

print(

    f"Recall: "
    f"{recall_ci[0] * 100:.2f}% "
    f"to "
    f"{recall_ci[1] * 100:.2f}%"
)


# ==========================================
# 11. Validation vs Test Comparison
# ==========================================

comparison_keys = [

    "accuracy",

    "precision",

    "recall",

    "f1_score",

    "f2_score",

    "roc_auc",

    "average_precision"
]

comparison_rows = []

for key in comparison_keys:

    validation_value = float(
        validation_metrics[key]
    )

    test_value = float(
        metrics[key]
    )

    comparison_rows.append({

        "Metric": key,

        "Validation": validation_value,

        "Test": test_value,

        "Difference": (
            test_value - validation_value
        ),

        "Difference_Percentage_Points": (

            test_value - validation_value

        ) * 100
    })

comparison = pd.DataFrame(
    comparison_rows
)

print("\n" + "=" * 60)
print("VALIDATION VS TEST COMPARISON")
print("=" * 60)

print(

    comparison.to_string(

        index=False,

        float_format=lambda x: f"{x:.6f}"
    )
)

comparison.to_csv(

    REPORTS_DIR /
    "validation_vs_test_comparison.csv",

    index=False
)


# ==========================================
# 12. Restore Original Time and Amount
# ==========================================

# Restore original units for financial analysis.
# This does not change model inputs.

original_scaled_values = scaler.inverse_transform(

    X_test[scaled_columns]
)

original_values = pd.DataFrame(

    original_scaled_values,

    columns=scaled_columns
)

original_amount = original_values[
    "Amount"
].to_numpy()

original_time = original_values[
    "Time"
].to_numpy()

# Remove tiny negative rounding artifacts.

assert (original_amount >= -1e-8).all()

assert (original_time >= -1e-8).all()

original_amount = np.maximum(
    original_amount,
    0
)

original_time = np.maximum(
    original_time,
    0
)


# ==========================================
# 13. Transaction-Level Results
# ==========================================

actual = y_test.to_numpy()

results_df = pd.DataFrame({

    "Transaction_Index": np.arange(
        total_transactions
    ),

    "Time": original_time,

    "Amount": original_amount,

    "Actual_Class": actual,

    "Predicted_Class": predictions,

    "Fraud_Score": fraud_scores
})

results_df["Outcome"] = np.select(

    [

        (actual == 0) &
        (predictions == 0),

        (actual == 0) &
        (predictions == 1),

        (actual == 1) &
        (predictions == 0),

        (actual == 1) &
        (predictions == 1)
    ],

    [

        "True Negative",

        "False Positive",

        "False Negative",

        "True Positive"
    ],

    default="Unknown"
)

results_df["Correct_Prediction"] = (

    actual == predictions
)

results_df.to_csv(

    REPORTS_DIR /
    "final_test_predictions.csv",

    index=False,

    float_format="%.17g"
)

print("\nTransaction-level predictions saved!")


# ==========================================
# 14. False Positive and Negative Analysis
# ==========================================

false_positives = results_df[

    results_df["Outcome"] ==
    "False Positive"

].copy()

false_negatives = results_df[

    results_df["Outcome"] ==
    "False Negative"

].copy()

false_positives.to_csv(

    REPORTS_DIR /
    "test_false_positives.csv",

    index=False
)

false_negatives.to_csv(

    REPORTS_DIR /
    "test_false_negatives.csv",

    index=False
)

print("\n--- Error Analysis ---")

print(
    "False positive transactions:",
    len(false_positives)
)

print(
    "False negative transactions:",
    len(false_negatives)
)

print("\nTop missed fraud transactions:")

print(

    false_negatives.sort_values(

        "Amount",

        ascending=False

    ).head(10).to_string(

        index=False
    )
)


# ==========================================
# 15. Fraud Amount Analysis
# ==========================================

total_fraud_amount = float(

    results_df.loc[

        results_df["Actual_Class"] == 1,

        "Amount"

    ].sum()
)

detected_fraud_amount = float(

    results_df.loc[

        results_df["Outcome"] ==
        "True Positive",

        "Amount"

    ].sum()
)

missed_fraud_amount = float(

    false_negatives["Amount"].sum()
)

false_alert_amount = float(

    false_positives["Amount"].sum()
)

amount_detection_rate = (

    detected_fraud_amount /
    total_fraud_amount

    if total_fraud_amount > 0

    else 0.0
)

assert np.isclose(

    total_fraud_amount,

    detected_fraud_amount +
    missed_fraud_amount
)

amount_metrics = {

    "total_fraud_transaction_amount":
        total_fraud_amount,

    "detected_fraud_transaction_amount":
        detected_fraud_amount,

    "missed_fraud_transaction_amount":
        missed_fraud_amount,

    "false_alert_transaction_amount":
        false_alert_amount,

    "fraud_amount_detection_rate":
        amount_detection_rate
}

print("\n" + "=" * 60)
print("FRAUD TRANSACTION AMOUNT ANALYSIS")
print("=" * 60)

print(

    f"Total fraud amount: "
    f"{total_fraud_amount:,.2f}"
)

print(

    f"Detected fraud amount: "
    f"{detected_fraud_amount:,.2f}"
)

print(

    f"Missed fraud amount: "
    f"{missed_fraud_amount:,.2f}"
)

print(

    f"False alert amount: "
    f"{false_alert_amount:,.2f}"
)

print(

    f"Fraud amount detection rate: "
    f"{amount_detection_rate * 100:.2f}%"
)

pd.DataFrame(

    [amount_metrics]

).to_csv(

    REPORTS_DIR /
    "test_fraud_amount_analysis.csv",

    index=False
)


# ==========================================
# 16. Prediction Latency Benchmark
# ==========================================

sample = X_test.iloc[[0]].copy()

# Warm-up prediction.

model.predict_proba(sample)

latencies = []

for _ in range(100):

    start = time.perf_counter()

    sample_score = model.predict_proba(

        sample

    )[0, 1]

    sample_prediction = int(

        sample_score >= effective_threshold
    )

    elapsed = (

        time.perf_counter() - start

    ) * 1000

    latencies.append(elapsed)

performance_metrics = {

    "batch_prediction_seconds":
        float(prediction_time),

    "batch_transactions_per_second":

        float(
            total_transactions /
            prediction_time
        ),

    "average_batch_time_per_transaction_ms":

        float(
            prediction_time /
            total_transactions * 1000
        ),

    "single_prediction_mean_ms":

        float(
            np.mean(latencies)
        ),

    "single_prediction_median_ms":

        float(
            np.median(latencies)
        ),

    "single_prediction_p95_ms":

        float(
            np.percentile(latencies, 95)
        ),

    "benchmark_iterations": 100
}

print("\n" + "=" * 60)
print("PREDICTION PERFORMANCE BENCHMARK")
print("=" * 60)

for key, value in performance_metrics.items():

    if isinstance(value, float):

        print(f"{key}: {value:.6f}")

    else:

        print(f"{key}: {value}")

pd.DataFrame(

    [performance_metrics]

).to_csv(

    REPORTS_DIR /
    "test_prediction_benchmark.csv",

    index=False
)


# ==========================================
# 17. Visualization Helper
# ==========================================

def save_figure(filename):

    plt.tight_layout()

    plt.savefig(

        FIGURES_DIR / filename,

        dpi=300,

        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", filename)


print("\nGenerating final test visualizations...")


# ==========================================
# 18. Visualization 1: Confusion Matrix
# ==========================================

plt.figure(figsize=(8, 6))

sns.heatmap(

    cm,

    annot=True,

    fmt="d",

    cmap="Blues",

    cbar=False,

    xticklabels=[
        "Legitimate",
        "Fraud"
    ],

    yticklabels=[
        "Legitimate",
        "Fraud"
    ]
)

plt.title(
    "FraudLens-AI - Final Test Confusion Matrix"
)

plt.xlabel("Predicted Class")

plt.ylabel("Actual Class")

save_figure(
    "final_test_confusion_matrix.png"
)


# ==========================================
# 19. Visualization 2: ROC Curve
# ==========================================

fpr, tpr, _ = roc_curve(

    y_test,

    fraud_scores
)

plt.figure(figsize=(8, 6))

plt.plot(

    fpr,

    tpr,

    linewidth=2,

    label=(
        f"Random Forest "
        f"(AUC = {metrics['roc_auc']:.4f})"
    )
)

plt.plot(

    [0, 1],

    [0, 1],

    linestyle="--",

    color="gray",

    label="Random Classifier"
)

plt.scatter(

    false_positive_rate,

    metrics["recall"],

    color="red",

    label="Locked Operating Point"
)

plt.title("Final Test ROC Curve")

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.legend()

save_figure(
    "final_test_roc_curve.png"
)


# ==========================================
# 20. Visualization 3: Precision-Recall
# ==========================================

precision_curve, recall_curve, _ = (

    precision_recall_curve(

        y_test,

        fraud_scores
    )
)

plt.figure(figsize=(8, 6))

plt.plot(

    recall_curve,

    precision_curve,

    linewidth=2,

    label=(

        f"Random Forest "

        f"(AP = "
        f"{metrics['average_precision']:.4f})"
    )
)

plt.axhline(

    y=y_test.mean(),

    linestyle="--",

    color="gray",

    label="No-Skill Baseline"
)

plt.scatter(

    metrics["recall"],

    metrics["precision"],

    color="red",

    label="Locked Operating Point"
)

plt.title("Final Test Precision-Recall Curve")

plt.xlabel("Recall")

plt.ylabel("Precision")

plt.xlim(0, 1.02)

plt.ylim(0, 1.05)

plt.legend()

save_figure(
    "final_test_precision_recall_curve.png"
)


# ==========================================
# 21. Visualization 4: Validation vs Test
# ==========================================

plot_comparison = comparison.set_index(

    "Metric"

)[

    ["Validation", "Test"]
]

plot_comparison.plot(

    kind="bar",

    figsize=(13, 7),

    color=[
        "steelblue",
        "seagreen"
    ]
)

plt.title("Validation vs Unseen Test Performance")

plt.ylabel("Metric Score")

plt.xlabel("Evaluation Metric")

plt.ylim(0, 1.10)

plt.xticks(

    rotation=30,

    ha="right"
)

plt.legend()

save_figure(
    "final_validation_vs_test.png"
)


# ==========================================
# 22. Visualization 5: Fraud Score Distribution
# ==========================================

plt.figure(figsize=(10, 6))

bins = np.linspace(
    0,
    1,
    51
)

plt.hist(

    fraud_scores[actual == 0],

    bins=bins,

    density=True,

    alpha=0.5,

    label="Legitimate",

    color="seagreen"
)

plt.hist(

    fraud_scores[actual == 1],

    bins=bins,

    density=True,

    alpha=0.5,

    label="Fraud",

    color="crimson"
)

plt.axvline(

    x=effective_threshold,

    color="black",

    linestyle="--",

    label="Locked Threshold"
)

plt.title("Test Fraud Score Distribution")

plt.xlabel("Model Fraud Score")

plt.ylabel("Density Within Class")

plt.legend()

save_figure(
    "final_test_score_distribution.png"
)


# ==========================================
# 23. Visualization 6: Fraud Detection
# ==========================================

plt.figure(figsize=(8, 6))

plt.bar(

    ["Detected Fraud", "Missed Fraud"],

    [tp, fn],

    color=[
        "seagreen",
        "crimson"
    ]
)

for index, value in enumerate(
    [tp, fn]
):

    plt.text(

        index,

        value + 0.5,

        str(value),

        ha="center",

        fontweight="bold"
    )

plt.title("Final Test Fraud Detection")

plt.ylabel("Number of Fraud Transactions")

plt.ylim(

    0,

    max(tp, fn) * 1.2 + 1
)

save_figure(
    "final_test_fraud_detection.png"
)


# ==========================================
# 24. Visualization 7: Fraud Amount Analysis
# ==========================================

plt.figure(figsize=(9, 6))

amount_labels = [

    "Detected Fraud Amount",

    "Missed Fraud Amount"
]

amount_values = [

    detected_fraud_amount,

    missed_fraud_amount
]

plt.bar(

    amount_labels,

    amount_values,

    color=[
        "seagreen",
        "crimson"
    ]
)

offset = max(
    amount_values
) * 0.02 + 0.01

for index, value in enumerate(
    amount_values
):

    plt.text(

        index,

        value + offset,

        f"{value:,.2f}",

        ha="center",

        fontweight="bold"
    )

plt.title("Detected vs Missed Fraud Amount")

plt.ylabel("Transaction Amount (Dataset Units)")

plt.ylim(

    0,

    max(amount_values) * 1.2 + 1
)

save_figure(
    "final_test_fraud_amount.png"
)


# ==========================================
# 25. Visualization 8: Confidence Intervals
# ==========================================

ci_labels = []

ci_values = []

ci_lower_errors = []

ci_upper_errors = []

for name, interval in [

    ("precision", precision_ci),

    ("recall", recall_ci)
]:

    if interval[0] is not None:

        estimate = metrics[name]

        ci_labels.append(
            name.capitalize()
        )

        ci_values.append(
            estimate
        )

        ci_lower_errors.append(

            max(
                0,
                estimate - interval[0]
            )
        )

        ci_upper_errors.append(

            max(
                0,
                interval[1] - estimate
            )
        )

plt.figure(figsize=(8, 5))

plt.errorbar(

    ci_labels,

    ci_values,

    yerr=[

        ci_lower_errors,

        ci_upper_errors
    ],

    fmt="o",

    markersize=9,

    capsize=7,

    color="steelblue"
)

plt.title("Test Precision and Recall - 95% CI")

plt.ylabel("Metric Score")

plt.ylim(0, 1.05)

save_figure(
    "final_test_confidence_intervals.png"
)


# ==========================================
# 26. Save Final Test Metrics
# ==========================================

metrics_df = pd.DataFrame([{

    "Model": model_name,

    "Model_Version": model_version,

    "Threshold": threshold,

    "Score_Tolerance": score_tolerance,

    **metrics
}])

metrics_df.to_csv(

    REPORTS_DIR /
    "final_test_metrics.csv",

    index=False,

    float_format="%.17g"
)

print("\nFinal test metrics saved!")


# ==========================================
# 27. Verify Model Was Not Modified
# ==========================================

final_bundle_hash = hashlib.sha256(

    bundle_path.read_bytes()

).hexdigest()

assert final_bundle_hash == bundle_hash

assert bundle["threshold"] == threshold

assert bundle["score_tolerance"] == (
    score_tolerance
)

print("\nModel artifact integrity verified!")

print("Model bundle remains unchanged.")


# ==========================================
# 28. Save Final Evaluation JSON
# ==========================================

evaluation_results = {

    "project_name": "FraudLens-AI",

    "model_name": model_name,

    "model_version": model_version,

    "model_bundle_sha256": bundle_hash,

    "evaluation_dataset": "Held-out test set",

    "decision_threshold": threshold,

    "score_tolerance": score_tolerance,

    "effective_threshold": effective_threshold,

    "validation_metrics": validation_metrics,

    "test_metrics": metrics,

    "confidence_intervals":
        confidence_intervals,

    "amount_analysis":
        amount_metrics,

    "prediction_benchmark":
        performance_metrics,

    "model_retrained": False,

    "threshold_changed": False,

    "model_artifact_modified": False,

    "test_evaluated": True,

    "score_calibrated": False,

    "evaluated_at_utc": datetime.now(

        timezone.utc

    ).isoformat()
}

with open(

    REPORTS_DIR /
    "final_evaluation_results.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        evaluation_results,

        file,

        indent=4,

        allow_nan=False
    )

print("Final evaluation JSON saved!")


# ==========================================
# 29. Save Complete Evaluation Report
# ==========================================

summary = f"""
FRAUDLENS-AI
FINAL UNSEEN TEST EVALUATION REPORT
==================================================

Model: {model_name}

Version: {model_version}

Decision Threshold: {threshold}

Score Tolerance: {score_tolerance}

Effective Threshold: {effective_threshold}

Model SHA-256:
{bundle_hash}

TEST DATASET
--------------------------------------------------

Total Transactions: {total_transactions}

Legitimate Transactions: {legitimate_transactions}

Fraud Transactions: {fraud_transactions}

Fraud Percentage: {fraud_percentage:.6f}%

FINAL TEST METRICS
--------------------------------------------------

{json.dumps(metrics, indent=4)}

CLASSIFICATION REPORT
--------------------------------------------------

{report}

CONFUSION MATRIX
--------------------------------------------------

{cm}

VALIDATION VS TEST
--------------------------------------------------

{comparison.to_string(index=False)}

CONFIDENCE INTERVALS
--------------------------------------------------

{json.dumps(confidence_intervals, indent=4)}

FRAUD TRANSACTION AMOUNT ANALYSIS
--------------------------------------------------

{json.dumps(amount_metrics, indent=4)}

PREDICTION PERFORMANCE
--------------------------------------------------

{json.dumps(performance_metrics, indent=4)}

EVALUATION INTEGRITY
--------------------------------------------------

No model retraining performed.

No threshold optimization performed.

The original deployment bundle remains unchanged.

The model was evaluated on the held-out test set.

LIMITATIONS
--------------------------------------------------

The dataset contains a small number of fraud cases.

Confidence intervals assume independent observations.

The dataset was split randomly using stratification.

Future chronological performance is not established.

Fraud scores are not calibrated probabilities.

Detected fraud amount is not verified financial savings.

Prediction benchmarks exclude API and preprocessing
overhead and depend on local hardware.

Production banking readiness has not been established.

==================================================
"""

(REPORTS_DIR / "final_test_summary.txt").write_text(

    summary,

    encoding="utf-8"
)

print("Final test summary report saved!")


# ==========================================
# 30. Final Output
# ==========================================

print("\n" + "=" * 60)

print("FINAL UNSEEN TEST EVALUATION COMPLETED!")

print("=" * 60)

print("\nModel:", model_name)

print("Model version:", model_version)

print("Decision threshold:", repr(threshold))

print("Test transactions:", total_transactions)

print("\nFinal Test Performance:")

print(

    f"Accuracy: "
    f"{metrics['accuracy'] * 100:.4f}%"
)

print(

    f"Precision: "
    f"{metrics['precision'] * 100:.2f}%"
)

print(

    f"Recall: "
    f"{metrics['recall'] * 100:.2f}%"
)

print(

    f"F1 Score: "
    f"{metrics['f1_score'] * 100:.2f}%"
)

print(

    f"F2 Score: "
    f"{metrics['f2_score'] * 100:.2f}%"
)

print(

    f"ROC AUC: "
    f"{metrics['roc_auc']:.6f}"
)

print(

    f"Average Precision: "
    f"{metrics['average_precision']:.6f}"
)

print("\nFraud detected:", tp)

print("Fraud missed:", fn)

print("False alerts:", fp)

print(

    f"Fraud amount detection rate: "
    f"{amount_detection_rate * 100:.2f}%"
)

print("\nNew visualizations generated: 8")

print("\nModel retrained: NO")

print("Threshold changed: NO")

print("Model integrity: VERIFIED")

print("\nReports saved in:")

print(REPORTS_DIR)

print("\nVisualizations saved in:")

print(FIGURES_DIR)

print("\nNext Phase: Explainable AI (SHAP)")
