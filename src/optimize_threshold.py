
# ==========================================
# FraudLens-AI
# Phase 8: Decision Threshold Optimization
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json

from pathlib import Path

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

MIN_RECALL = 0.80

sns.set_theme(style="whitegrid")


# ==========================================
# 2. Load Validation Data
# ==========================================

print("=" * 60)
print("FRAUDLENS-AI - THRESHOLD OPTIMIZATION")
print("=" * 60)

X_val = pd.read_csv(
    PROCESSED_DIR / "X_val.csv"
)

y_val = pd.read_csv(
    PROCESSED_DIR / "y_val.csv"
)["Class"]

print("\nValidation data loaded successfully!")

print("Validation shape:", X_val.shape)
print("Legitimate cases:", int((y_val == 0).sum()))
print("Fraud cases:", int((y_val == 1).sum()))

assert len(X_val) == len(y_val)
assert np.isfinite(X_val.to_numpy()).all()
assert set(y_val.unique()) == {0, 1}

print("Data validation passed!")

# No training or test data required.
# Test dataset remains untouched.


# ==========================================
# 3. Previously Trained Models
# ==========================================

model_files = {

    "Baseline Logistic Regression":
        "logistic_regression.joblib",

    "Class Weighted Logistic Regression":
        "logistic_weighted.joblib",

    "Random Oversampling Logistic Regression":
        "logistic_ros.joblib",

    "SMOTE Logistic Regression":
        "logistic_smote.joblib",

    "Random Forest":
        "random_forest.joblib",

    "Weighted Random Forest":
        "random_forest_weighted.joblib",

    "XGBoost":
        "xgboost.joblib",

    "Weighted XGBoost":
        "xgboost_weighted.joblib",

    "Tuned Random Forest":
        "random_forest_tuned.joblib",

    "Tuned XGBoost":
        "xgboost_tuned.joblib"
}

for filename in model_files.values():

    if not (MODELS_DIR / filename).exists():

        raise FileNotFoundError(
            f"Missing model: {filename}"
        )

print("\nAll 10 model files found!")


# ==========================================
# 4. Storage
# ==========================================

results = []
threshold_tables = []
model_scores = {}

report_sections = []


# ==========================================
# 5. Evaluation Function
# ==========================================

def evaluate_threshold(
    name,
    strategy,
    threshold,
    scores
):

    predictions = (
        scores >= threshold
    ).astype(int)

    cm = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    metrics = {

        "Model": name,

        "Strategy": strategy,

        "Threshold": float(threshold),

        "Accuracy": accuracy_score(
            y_val, predictions
        ),

        "Precision": precision_score(
            y_val,
            predictions,
            zero_division=0
        ),

        "Recall": recall_score(
            y_val,
            predictions,
            zero_division=0
        ),

        "F1 Score": f1_score(
            y_val,
            predictions,
            zero_division=0
        ),

        "F2 Score": fbeta_score(
            y_val,
            predictions,
            beta=2,
            zero_division=0
        ),

        "ROC AUC": roc_auc_score(
            y_val, scores
        ),

        "Average Precision":
            average_precision_score(
                y_val, scores
            ),

        "True Negatives": int(tn),
        "False Positives": int(fp),
        "False Negatives": int(fn),
        "True Positives": int(tp)
    }

    results.append(metrics)

    return metrics


# ==========================================
# 6. Find Candidate Thresholds
# ==========================================

def find_thresholds(scores):

    precision, recall, thresholds = (
        precision_recall_curve(
            y_val,
            scores
        )
    )

    # Last precision/recall point has
    # no corresponding threshold.

    precision = precision[:-1]
    recall = recall[:-1]

    f1 = np.divide(

        2 * precision * recall,

        precision + recall,

        out=np.zeros_like(precision),

        where=(precision + recall) > 0
    )

    f2 = np.divide(

        5 * precision * recall,

        4 * precision + recall,

        out=np.zeros_like(precision),

        where=(4 * precision + recall) > 0
    )

    total_fraud = int((y_val == 1).sum())

    true_positives = np.rint(
        recall * total_fraud
    ).astype(int)

    predicted_positives = np.divide(

        true_positives,

        precision,

        out=np.zeros_like(precision),

        where=precision > 0
    )

    false_positives = np.rint(
        predicted_positives - true_positives
    ).astype(int)

    # Exact false positive counts from
    # sorted legitimate scores.

    legitimate_scores = np.sort(
        scores[y_val.to_numpy() == 0]
    )

    false_positives = (
        len(legitimate_scores)
        - np.searchsorted(
            legitimate_scores,
            thresholds,
            side="left"
        )
    )

    table = pd.DataFrame({

        "Threshold": thresholds,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "F2 Score": f2,

        "True Positives": true_positives,

        "False Positives": false_positives,

        "False Negatives":
            total_fraud - true_positives
    })

    return table


# ==========================================
# 7. Optimize All Models
# ==========================================

for index, (name, filename) in enumerate(
    model_files.items(),
    start=1
):

    print("\n" + "=" * 60)

    print(
        f"OPTIMIZING MODEL "
        f"{index}/{len(model_files)}: {name}"
    )

    print("=" * 60)

    model = joblib.load(
        MODELS_DIR / filename
    )

    assert list(model.classes_) == [0, 1]

    if hasattr(model, "feature_names_in_"):

        assert list(model.feature_names_in_) == (
            list(X_val.columns)
        )

    scores = model.predict_proba(
        X_val
    )[:, 1].astype(float)

    assert np.isfinite(scores).all()

    model_scores[name] = scores

    # Default threshold

    evaluate_threshold(
        name,
        "Default 0.5",
        0.5,
        scores
    )

    # Search all distinct score thresholds

    table = find_thresholds(scores)

    table["Model"] = name

    threshold_tables.append(table)

    # Best F1 threshold

    best_f1 = table.sort_values(

        [
            "F1 Score",
            "False Positives",
            "Threshold"
        ],

        ascending=[
            False, True, False
        ]

    ).iloc[0]

    evaluate_threshold(
        name,
        "Maximum F1",
        best_f1["Threshold"],
        scores
    )

    # Best F2 threshold

    best_f2 = table.sort_values(

        [
            "F2 Score",
            "False Positives",
            "Threshold"
        ],

        ascending=[
            False, True, False
        ]

    ).iloc[0]

    evaluate_threshold(
        name,
        "Maximum F2",
        best_f2["Threshold"],
        scores
    )

    # Minimum recall strategy

    eligible = table[
        table["Recall"] >= MIN_RECALL
    ]

    if not eligible.empty:

        best_recall = eligible.sort_values(

            [
                "False Positives",
                "Recall",
                "Precision",
                "Threshold"
            ],

            ascending=[
                True, False, False, False
            ]

        ).iloc[0]

        evaluate_threshold(
            name,
            "Minimum 80% Recall",
            best_recall["Threshold"],
            scores
        )

    # Print current model results

    current_results = pd.DataFrame(
        [
            result for result in results
            if result["Model"] == name
        ]
    )

    print(
        current_results[
            [
                "Strategy",
                "Threshold",
                "Precision",
                "Recall",
                "F1 Score",
                "F2 Score",
                "False Positives",
                "False Negatives",
                "True Positives"
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    del model


# ==========================================
# 8. Save All Threshold Results
# ==========================================

comparison = pd.DataFrame(results)

comparison.to_csv(

    REPORTS_DIR /
    "threshold_optimization_results.csv",

    index=False
)

all_thresholds = pd.concat(
    threshold_tables,
    ignore_index=True
)

all_thresholds.to_csv(

    REPORTS_DIR /
    "all_threshold_candidates.csv",

    index=False
)

print("\nAll threshold results saved!")


# ==========================================
# 9. Compare Best Operating Points
# ==========================================

f1_results = comparison[
    comparison["Strategy"] == "Maximum F1"
].copy()

f2_results = comparison[
    comparison["Strategy"] == "Maximum F2"
].copy()

recall_results = comparison[
    comparison["Strategy"] == "Minimum 80% Recall"
].copy()

f1_results = f1_results.sort_values(

    ["F1 Score", "False Positives"],

    ascending=[False, True]
)

f2_results = f2_results.sort_values(

    ["F2 Score", "False Positives"],

    ascending=[False, True]
)

recall_results = recall_results.sort_values(

    ["False Positives", "Recall", "Precision"],

    ascending=[True, False, False]
)

display_columns = [

    "Model",
    "Threshold",
    "Precision",
    "Recall",
    "F1 Score",
    "F2 Score",
    "False Positives",
    "False Negatives",
    "True Positives"
]

print("\n" + "=" * 60)
print("MAXIMUM F1 MODEL COMPARISON")
print("=" * 60)

print(
    f1_results[display_columns].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\n" + "=" * 60)
print("MAXIMUM F2 MODEL COMPARISON")
print("=" * 60)

print(
    f2_results[display_columns].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\n" + "=" * 60)
print("MINIMUM 80% RECALL COMPARISON")
print("=" * 60)

print(
    recall_results[display_columns].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# ==========================================
# 10. Best Candidates
# ==========================================

best_f1_candidate = f1_results.iloc[0]

best_f2_candidate = f2_results.iloc[0]

best_recall_candidate = recall_results.iloc[0]

candidates = {

    "Best F1": best_f1_candidate,

    "Best F2": best_f2_candidate,

    "Minimum 80% Recall":
        best_recall_candidate
}

candidate_config = {}

print("\n" + "=" * 60)
print("BEST OPTIMIZED CANDIDATES")
print("=" * 60)

for strategy, candidate in candidates.items():

    print(f"\n--- {strategy} ---")

    print("Model:", candidate["Model"])

    print(
        f"Threshold: "
        f"{candidate['Threshold']:.8f}"
    )

    print(
        f"Precision: "
        f"{candidate['Precision']:.6f}"
    )

    print(
        f"Recall: "
        f"{candidate['Recall']:.6f}"
    )

    print(
        f"F1 Score: "
        f"{candidate['F1 Score']:.6f}"
    )

    print(
        f"F2 Score: "
        f"{candidate['F2 Score']:.6f}"
    )

    print(
        "Fraud detected:",
        candidate["True Positives"]
    )

    print(
        "Fraud missed:",
        candidate["False Negatives"]
    )

    print(
        "False alerts:",
        candidate["False Positives"]
    )

    candidate_config[strategy] = {

        "model_name":
            candidate["Model"],

        "model_file":
            model_files[candidate["Model"]],

        "threshold":
            float(candidate["Threshold"]),

        "precision":
            float(candidate["Precision"]),

        "recall":
            float(candidate["Recall"]),

        "f1_score":
            float(candidate["F1 Score"]),

        "f2_score":
            float(candidate["F2 Score"]),

        "false_positives":
            int(candidate["False Positives"]),

        "false_negatives":
            int(candidate["False Negatives"]),

        "true_positives":
            int(candidate["True Positives"])
    }


# ==========================================
# 11. Save Candidate Configuration
# ==========================================

with open(

    REPORTS_DIR /
    "optimized_model_candidates.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(
        candidate_config,
        file,
        indent=4
    )

pd.DataFrame(
    list(candidates.values())
).to_csv(

    REPORTS_DIR /
    "best_threshold_candidates.csv",

    index=False
)


# ==========================================
# 12. Default vs Optimized F1
# ==========================================

default_results = comparison[
    comparison["Strategy"] == "Default 0.5"
]

before_after = default_results[
    ["Model", "F1 Score"]
].merge(

    f1_results[
        ["Model", "F1 Score"]
    ],

    on="Model",

    suffixes=("_Default", "_Optimized")
)

before_after = before_after.set_index(
    "Model"
)

before_after.columns = [
    "Default Threshold",
    "Optimized Threshold"
]

before_after.plot(
    kind="barh",
    figsize=(13, 9)
)

plt.title("F1 Score Before and After Threshold Optimization")
plt.xlabel("F1 Score")
plt.ylabel("Model")
plt.xlim(0, 1.05)

plt.tight_layout()

plt.savefig(

    FIGURES_DIR /
    "threshold_before_after_f1.png",

    dpi=300
)

plt.close()


# ==========================================
# 13. Threshold vs Performance
# ==========================================

selected_name = best_f1_candidate["Model"]

selected_table = all_thresholds[
    all_thresholds["Model"] == selected_name
].sort_values("Threshold")

plt.figure(figsize=(12, 7))

for metric in [
    "Precision",
    "Recall",
    "F1 Score",
    "F2 Score"
]:

    plt.plot(

        selected_table["Threshold"],

        selected_table[metric],

        label=metric,

        linewidth=1.5
    )

plt.axvline(

    x=0.5,

    linestyle="--",

    color="gray",

    label="Default Threshold"
)

plt.axvline(

    x=best_f1_candidate["Threshold"],

    linestyle="--",

    color="red",

    label="Best F1 Threshold"
)

plt.title(
    f"{selected_name} - Threshold Performance"
)

plt.xlabel("Decision Threshold")
plt.ylabel("Score")
plt.xlim(0, 1)
plt.ylim(0, 1.05)
plt.legend()

plt.tight_layout()

plt.savefig(

    FIGURES_DIR /
    "threshold_performance_curves.png",

    dpi=300
)

plt.close()


# ==========================================
# 14. Optimized Confusion Matrices
# ==========================================

fig, axes = plt.subplots(
    1, 3,
    figsize=(18, 6)
)

for ax, (strategy, candidate) in zip(

    axes,

    candidates.items()
):

    scores = model_scores[
        candidate["Model"]
    ]

    predictions = (

        scores >= candidate["Threshold"]

    ).astype(int)

    cm = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    )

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
        ],

        ax=ax
    )

    ax.set_title(

        f"{strategy}\n"
        f"{candidate['Model']}\n"
        f"Threshold: "
        f"{candidate['Threshold']:.6f}",

        fontsize=10
    )

    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")

plt.tight_layout()

plt.savefig(

    FIGURES_DIR /
    "optimized_confusion_matrices.png",

    dpi=300
)

plt.close()


# ==========================================
# 15. Optimized Model Comparison
# ==========================================

plot_data = f1_results.set_index(
    "Model"
)[
    [
        "Precision",
        "Recall",
        "F1 Score",
        "F2 Score"
    ]
]

plot_data.plot(
    kind="barh",
    figsize=(14, 10)
)

plt.title("Models at Optimized F1 Thresholds")
plt.xlabel("Score")
plt.ylabel("Model")
plt.xlim(0, 1.05)

plt.legend()
plt.tight_layout()

plt.savefig(

    FIGURES_DIR /
    "optimized_model_performance.png",

    dpi=300
)

plt.close()


# ==========================================
# 16. False Alert Comparison
# ==========================================

recall_plot = recall_results.set_index(
    "Model"
)["False Positives"]

recall_plot.sort_values().plot(

    kind="barh",

    figsize=(12, 8),

    color="darkorange"
)

plt.title("False Alerts at Minimum 80% Recall")
plt.xlabel("False Positive Transactions")
plt.ylabel("Model")

plt.tight_layout()

plt.savefig(

    FIGURES_DIR /
    "optimized_false_alerts.png",

    dpi=300
)

plt.close()


# ==========================================
# 17. Fraud Detection Comparison
# ==========================================

fraud_plot = f2_results.set_index(
    "Model"
)[
    [
        "True Positives",
        "False Negatives"
    ]
]

fraud_plot.columns = [
    "Detected Fraud",
    "Missed Fraud"
]

fraud_plot.plot(

    kind="barh",

    stacked=True,

    figsize=(13, 8),

    color=["seagreen", "crimson"]
)

plt.title("Fraud Detection at Optimized F2 Thresholds")
plt.xlabel("Number of Fraud Transactions")
plt.ylabel("Model")

plt.tight_layout()

plt.savefig(

    FIGURES_DIR /
    "optimized_fraud_detection.png",

    dpi=300
)

plt.close()


# ==========================================
# 18. Save Candidate Predictions
# ==========================================

predictions_df = pd.DataFrame({

    "Actual_Class": y_val.to_numpy()
})

for strategy, candidate in candidates.items():

    safe_name = (
        strategy.lower()
        .replace(" ", "_")
        .replace("%", "percent")
    )

    scores = model_scores[
        candidate["Model"]
    ]

    predictions = (

        scores >= candidate["Threshold"]

    ).astype(int)

    predictions_df[
        f"{safe_name}_score"
    ] = scores

    predictions_df[
        f"{safe_name}_prediction"
    ] = predictions

    report = classification_report(

        y_val,

        predictions,

        labels=[0, 1],

        target_names=[
            "Legitimate",
            "Fraud"
        ],

        zero_division=0
    )

    report_sections.append(

        f"\n{strategy}\n"

        f"Model: {candidate['Model']}\n"

        f"Threshold: "
        f"{candidate['Threshold']}\n\n"

        f"{report}\n"
    )

predictions_df.to_csv(

    REPORTS_DIR /
    "optimized_validation_predictions.csv",

    index=False
)


# ==========================================
# 19. Save Summary Report
# ==========================================

summary = f"""
FRAUDLENS-AI
DECISION THRESHOLD OPTIMIZATION REPORT
==================================================

Validation samples: {len(X_val)}

Models evaluated: {len(model_files)}

Operating points evaluated: {len(comparison)}

Default threshold: 0.5

Minimum recall target: {MIN_RECALL}

OPTIMIZATION STRATEGIES
--------------------------------------------------

1. Default Threshold
2. Maximum F1
3. Maximum F2
4. Minimum 80% Recall

BEST CANDIDATES
--------------------------------------------------

{json.dumps(candidate_config, indent=4)}

MAXIMUM F1 COMPARISON
--------------------------------------------------

{f1_results.to_string(index=False)}

MAXIMUM F2 COMPARISON
--------------------------------------------------

{f2_results.to_string(index=False)}

MINIMUM RECALL COMPARISON
--------------------------------------------------

{recall_results.to_string(index=False)}

CLASSIFICATION REPORTS
--------------------------------------------------

{''.join(report_sections)}

NOTES
--------------------------------------------------

No models were retrained.
Thresholds selected using validation data only.
All distinct validation score thresholds considered.
Test dataset remains untouched.
The minimum recall target is experimental.
Model scores may require probability calibration.
Validation metrics are model-selection estimates.
Final model selection is pending.

==================================================
"""

(REPORTS_DIR / "threshold_summary.txt").write_text(

    summary,

    encoding="utf-8"
)


# ==========================================
# 20. Final Output
# ==========================================

print("\n" + "=" * 60)

print("THRESHOLD OPTIMIZATION COMPLETED!")

print("=" * 60)

print("\nModels evaluated:", len(model_files))

print(
    "Operating points evaluated:",
    len(comparison)
)

print("Optimization strategies: 3")

print("New visualizations generated: 6")

print("\nReports saved in:")
print(REPORTS_DIR)

print("\nVisualizations saved in:")
print(FIGURES_DIR)

print("\nTest dataset remains untouched.")

print("\nNext Phase: Final Model Selection")
