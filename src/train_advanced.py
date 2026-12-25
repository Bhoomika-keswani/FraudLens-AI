
# ==========================================
# FraudLens-AI
# Phase 6: Advanced Machine Learning
# Random Forest and XGBoost
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import time

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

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
print("FRAUDLENS-AI - ADVANCED MACHINE LEARNING")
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

# Test dataset remains untouched.


# ==========================================
# 3. Validate Data
# ==========================================

assert len(X_train) == len(y_train)
assert len(X_val) == len(y_val)

assert X_train.columns.equals(X_val.columns)

assert np.isfinite(X_train.to_numpy()).all()
assert np.isfinite(X_val.to_numpy()).all()

assert set(y_train.unique()) == {0, 1}
assert set(y_val.unique()) == {0, 1}

print("Data validation passed!")


# ==========================================
# 4. Calculate Class Imbalance Ratio
# ==========================================

class_counts = y_train.value_counts()

legitimate = class_counts[0]
fraudulent = class_counts[1]

imbalance_ratio = legitimate / fraudulent

print("\n--- Training Class Distribution ---")

print("Legitimate:", legitimate)
print("Fraudulent:", fraudulent)

print(
    f"Imbalance ratio: {imbalance_ratio:.2f}:1"
)


# ==========================================
# 5. Define Advanced Models
# ==========================================

models = {

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight=None
    ),

    "Weighted Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced_subsample"
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        scale_pos_weight=1,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "Weighted XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        scale_pos_weight=imbalance_ratio,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
}

model_filenames = {
    "Random Forest": "random_forest.joblib",
    "Weighted Random Forest": "random_forest_weighted.joblib",
    "XGBoost": "xgboost.joblib",
    "Weighted XGBoost": "xgboost_weighted.joblib"
}


# ==========================================
# 6. Evaluation Function
# ==========================================

results = []
model_outputs = {}
report_sections = []


def evaluate_model(
    name,
    model,
    training_time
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
# 7. Train All Advanced Models
# ==========================================

for index, (name, model) in enumerate(
    models.items(),
    start=1
):

    print("\n" + "=" * 60)

    print(
        f"TRAINING MODEL {index}/{len(models)}: {name}"
    )

    print("=" * 60)

    start_time = time.perf_counter()

    model.fit(
        X_train,
        y_train
    )

    training_time = (
        time.perf_counter() - start_time
    )

    print(f"\n{name} trained successfully!")

    print(
        f"Training time: {training_time:.4f} seconds"
    )

    evaluate_model(
        name,
        model,
        training_time
    )

    model_path = (
        MODELS_DIR / model_filenames[name]
    )

    joblib.dump(
        model,
        model_path
    )

    print(f"Model saved: {model_path.name}")


# ==========================================
# 8. Advanced Model Comparison
# ==========================================

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    "Average Precision",
    ascending=False
).reset_index(drop=True)

print("\n" + "=" * 60)
print("ADVANCED MODEL COMPARISON")
print("=" * 60)

print(
    comparison.to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}"
    )
)

comparison.to_csv(
    REPORTS_DIR / "advanced_model_comparison.csv",
    index=False
)


# ==========================================
# 9. Compare With Previous Models
# ==========================================

previous_comparison = pd.read_csv(
    REPORTS_DIR / "imbalance_model_comparison.csv"
)

all_models_comparison = pd.concat(
    [
        previous_comparison,
        comparison
    ],
    ignore_index=True
)

all_models_comparison = (
    all_models_comparison.sort_values(
        "Average Precision",
        ascending=False
    ).reset_index(drop=True)
)

print("\n" + "=" * 60)
print("OVERALL MODEL COMPARISON")
print("=" * 60)

print(
    all_models_comparison.to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}"
    )
)

all_models_comparison.to_csv(
    REPORTS_DIR / "all_models_comparison.csv",
    index=False
)


# ==========================================
# 10. Confusion Matrix Visualization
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

    ax.set_title(name)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")

fig.suptitle(
    "Advanced Models - Confusion Matrices",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "advanced_confusion_matrices.png",
    dpi=300
)

plt.close()


# ==========================================
# 11. ROC Curve Comparison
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

plt.title("Advanced Models - ROC Curves")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "advanced_roc_curves.png",
    dpi=300
)

plt.close()


# ==========================================
# 12. Precision-Recall Curves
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

plt.title("Advanced Models - Precision-Recall Curves")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend()

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "advanced_pr_curves.png",
    dpi=300
)

plt.close()


# ==========================================
# 13. Overall Performance Visualization
# ==========================================

metrics_to_plot = [
    "Precision",
    "Recall",
    "F1 Score",
    "Average Precision"
]

plot_data = all_models_comparison.set_index(
    "Model"
)[metrics_to_plot]

plot_data.plot(
    kind="barh",
    figsize=(14, 10)
)

plt.title("FraudLens-AI - Overall Model Comparison")
plt.xlabel("Score")
plt.ylabel("Machine Learning Model")
plt.xlim(0, 1.05)

plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "all_models_performance.png",
    dpi=300
)

plt.close()


# ==========================================
# 14. Detected vs Missed Fraud
# ==========================================

fraud_comparison = (
    all_models_comparison.set_index("Model")[
        ["True Positives", "False Negatives"]
    ]
)

fraud_comparison.columns = [
    "Detected Fraud",
    "Missed Fraud"
]

fraud_comparison.plot(
    kind="barh",
    stacked=True,
    figsize=(13, 8),
    color=["seagreen", "crimson"]
)

plt.title("All Models - Detected vs Missed Fraud")
plt.xlabel("Number of Fraud Transactions")
plt.ylabel("Model")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "all_models_fraud_detection.png",
    dpi=300
)

plt.close()


# ==========================================
# 15. False Positive Comparison
# ==========================================

false_alerts = (
    all_models_comparison.set_index("Model")[
        "False Positives"
    ]
)

false_alerts.sort_values().plot(
    kind="barh",
    figsize=(12, 7),
    color="darkorange"
)

plt.title("False Fraud Alerts by Model")
plt.xlabel("Number of False Positives")
plt.ylabel("Model")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "all_models_false_alerts.png",
    dpi=300
)

plt.close()


# ==========================================
# 16. Feature Importance
# ==========================================

importance_results = []

for name, model in models.items():

    importance = pd.DataFrame({
        "Feature": X_train.columns,
        "Importance": model.feature_importances_
    })

    importance = importance.sort_values(
        "Importance",
        ascending=False
    )

    importance["Model"] = name

    importance_results.append(
        importance
    )

    print(f"\n--- {name}: Top 10 Features ---")

    print(
        importance.head(10).to_string(
            index=False
        )
    )

    top_features = importance.head(15)

    plt.figure(figsize=(10, 7))

    sns.barplot(
        data=top_features,
        x="Importance",
        y="Feature",
        color="steelblue"
    )

    plt.title(f"{name} - Top 15 Feature Importances")
    plt.xlabel("Feature Importance")
    plt.ylabel("Feature")

    plt.tight_layout()

    safe_name = name.lower().replace(
        " ", "_"
    )

    plt.savefig(
        FIGURES_DIR /
        f"{safe_name}_feature_importance.png",
        dpi=300
    )

    plt.close()


feature_importance_df = pd.concat(
    importance_results,
    ignore_index=True
)

feature_importance_df.to_csv(
    REPORTS_DIR / "advanced_feature_importance.csv",
    index=False
)


# ==========================================
# 17. Identify Best Candidates
# ==========================================

best_ap = all_models_comparison.loc[
    all_models_comparison[
        "Average Precision"
    ].idxmax()
]

best_f1 = all_models_comparison.loc[
    all_models_comparison[
        "F1 Score"
    ].idxmax()
]

best_recall = all_models_comparison.loc[
    all_models_comparison[
        "Recall"
    ].idxmax()
]

best_precision = all_models_comparison.loc[
    all_models_comparison[
        "Precision"
    ].idxmax()
]

print("\n" + "=" * 60)
print("BEST MODEL CANDIDATES")
print("=" * 60)

print(
    f"\nHighest Average Precision: "
    f"{best_ap['Model']} "
    f"({best_ap['Average Precision']:.6f})"
)

print(
    f"Highest F1 Score: "
    f"{best_f1['Model']} "
    f"({best_f1['F1 Score']:.6f})"
)

print(
    f"Highest Recall: "
    f"{best_recall['Model']} "
    f"({best_recall['Recall']:.6f})"
)

print(
    f"Highest Precision: "
    f"{best_precision['Model']} "
    f"({best_precision['Precision']:.6f})"
)


# ==========================================
# 18. Save Validation Predictions
# ==========================================

predictions_df = pd.DataFrame({
    "Actual_Class": y_val.to_numpy()
})

for name, output in model_outputs.items():

    safe_name = name.lower().replace(
        " ", "_"
    )

    predictions_df[
        f"{safe_name}_prediction"
    ] = output["predictions"]

    predictions_df[
        f"{safe_name}_probability"
    ] = output["probabilities"]

predictions_df.to_csv(
    REPORTS_DIR / "advanced_validation_predictions.csv",
    index=False
)


# ==========================================
# 19. Save Summary Report
# ==========================================

summary = f"""
FRAUDLENS-AI
ADVANCED MACHINE LEARNING REPORT
==================================================

Training samples: {len(X_train)}
Validation samples: {len(X_val)}

Input features: {X_train.shape[1]}

Training imbalance ratio: {imbalance_ratio:.2f}:1

ADVANCED MODELS
--------------------------------------------------

1. Random Forest
2. Weighted Random Forest
3. XGBoost
4. Weighted XGBoost

OVERALL MODEL COMPARISON
--------------------------------------------------

{all_models_comparison.to_string(index=False)}

BEST CANDIDATES
--------------------------------------------------

Highest Average Precision:
{best_ap['Model']}

Highest F1 Score:
{best_f1['Model']}

Highest Recall:
{best_recall['Model']}

Highest Precision:
{best_precision['Model']}

CLASSIFICATION REPORTS
--------------------------------------------------

{''.join(report_sections)}

NOTES
--------------------------------------------------

All models evaluated on validation data.
Decision threshold: 0.5
Test dataset remains untouched.
Hyperparameters are initial experimental values.
Final model selection has not been performed.
Feature importance is not causal explanation.
Weighted model scores may require calibration.

==================================================
"""

(REPORTS_DIR / "advanced_summary.txt").write_text(
    summary,
    encoding="utf-8"
)


# ==========================================
# 20. Final Output
# ==========================================

print("\n" + "=" * 60)
print("ADVANCED MACHINE LEARNING COMPLETED!")
print("=" * 60)

print("\nModels saved in:")
print(MODELS_DIR)

print("\nReports saved in:")
print(REPORTS_DIR)

print("\nVisualizations saved in:")
print(FIGURES_DIR)

print("\nNew models trained: 4")
print("Overall models compared: 8")
print("Total visualizations generated: 10")

print("\nNext Phase: Hyperparameter Tuning")
