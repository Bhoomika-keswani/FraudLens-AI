
# ==========================================
# FraudLens-AI
# Phase 7: Hyperparameter Tuning
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import time
import json

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold
)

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
print("FRAUDLENS-AI - HYPERPARAMETER TUNING")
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

print("\nDatasets loaded successfully!")

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)

assert len(X_train) == len(y_train)
assert len(X_val) == len(y_val)
assert X_train.columns.equals(X_val.columns)

assert np.isfinite(X_train.to_numpy()).all()
assert np.isfinite(X_val.to_numpy()).all()

assert set(y_train.unique()) == {0, 1}
assert set(y_val.unique()) == {0, 1}

print("Data validation passed!")

# Test dataset remains untouched.


# ==========================================
# 3. Class Imbalance Ratio
# ==========================================

class_counts = y_train.value_counts()

imbalance_ratio = (
    class_counts[0] / class_counts[1]
)

print(
    f"\nClass imbalance ratio: "
    f"{imbalance_ratio:.2f}:1"
)


# ==========================================
# 4. Stratified Cross-Validation
# ==========================================

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=RANDOM_STATE
)

N_ITER = 6

print("\n--- Search Configuration ---")

print("Search method: RandomizedSearchCV")
print("Cross-validation folds: 3")
print("Candidates per model:", N_ITER)
print("Scoring metric: Average Precision")

print(
    "Total cross-validation fits:",
    N_ITER * 3 * 2
)


# ==========================================
# 5. Random Forest Search Space
# ==========================================

rf_model = RandomForestClassifier(
    random_state=RANDOM_STATE,
    n_jobs=-1
)

rf_params = {

    "n_estimators": [
        100, 150, 200
    ],

    "max_depth": [
        10, 15, 20, None
    ],

    "min_samples_split": [
        2, 5, 10
    ],

    "min_samples_leaf": [
        1, 2, 4
    ],

    "max_features": [
        "sqrt", "log2", 0.5
    ],

    "class_weight": [
        None,
        "balanced",
        "balanced_subsample"
    ]
}


# ==========================================
# 6. XGBoost Search Space
# ==========================================

xgb_model = XGBClassifier(
    objective="binary:logistic",
    eval_metric="aucpr",
    tree_method="hist",
    random_state=RANDOM_STATE,
    n_jobs=-1
)

xgb_params = {

    "n_estimators": [
        100, 200, 300
    ],

    "max_depth": [
        3, 4, 5, 6
    ],

    "learning_rate": [
        0.01, 0.05, 0.1
    ],

    "subsample": [
        0.7, 0.8, 1.0
    ],

    "colsample_bytree": [
        0.7, 0.8, 1.0
    ],

    "min_child_weight": [
        1, 3, 5
    ],

    "gamma": [
        0, 0.1, 0.3
    ],

    "reg_alpha": [
        0, 0.1, 1
    ],

    "reg_lambda": [
        1, 5, 10
    ],

    "scale_pos_weight": [
        1,
        10,
        50,
        100,
        float(imbalance_ratio)
    ]
}


# ==========================================
# 7. Search and Evaluation Function
# ==========================================

results = []
best_parameters = {}
model_outputs = {}
cv_tables = []
report_sections = []


def tune_and_evaluate(
    name,
    estimator,
    parameters,
    filename
):

    print("\n" + "=" * 60)
    print(f"TUNING MODEL: {name}")
    print("=" * 60)

    search = RandomizedSearchCV(

        estimator=estimator,

        param_distributions=parameters,

        n_iter=N_ITER,

        scoring="average_precision",

        cv=cv,

        random_state=RANDOM_STATE,

        n_jobs=1,

        verbose=2,

        refit=True,

        return_train_score=False,

        error_score="raise"
    )

    start_time = time.perf_counter()

    search.fit(
        X_train,
        y_train
    )

    tuning_time = (
        time.perf_counter() - start_time
    )

    best_model = search.best_estimator_

    print("\nTuning completed successfully!")

    print(
        f"Tuning time: {tuning_time:.2f} seconds"
    )

    print(
        f"Best CV Average Precision: "
        f"{search.best_score_:.6f}"
    )

    print("\nBest Hyperparameters:")

    for key, value in search.best_params_.items():
        print(f"{key}: {value}")

    best_parameters[name] = search.best_params_

    # Evaluate on separate validation data

    predictions = best_model.predict(
        X_val
    )

    probabilities = best_model.predict_proba(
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

        "ROC AUC": roc_auc_score(
            y_val,
            probabilities
        ),

        "Average Precision": average_precision_score(
            y_val,
            probabilities
        ),

        "True Negatives": int(tn),
        "False Positives": int(fp),
        "False Negatives": int(fn),
        "True Positives": int(tp),

        "Training Time": search.refit_time_,

        "CV Average Precision": search.best_score_,

        "Tuning Time": tuning_time
    }

    results.append(metrics)

    model_outputs[name] = {
        "predictions": predictions,
        "probabilities": probabilities,
        "confusion_matrix": cm
    }

    print(f"\n--- {name} Validation Results ---")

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

    print("\nConfusion Matrix:")
    print(cm)

    report_sections.append(
        f"\n{name}\n"
        f"{'=' * 50}\n"
        f"Best Parameters:\n"
        f"{search.best_params_}\n\n"
        f"{report}\n"
        f"Confusion Matrix:\n{cm}\n"
    )

    # Save cross-validation results

    cv_results = pd.DataFrame(
        search.cv_results_
    )

    cv_results["Model"] = name

    cv_results = cv_results.sort_values(
        "rank_test_score"
    )

    cv_tables.append(cv_results)

    # Save tuned model

    joblib.dump(
        best_model,
        MODELS_DIR / filename
    )

    print(f"\nModel saved: {filename}")

    return best_model


# ==========================================
# 8. Tune Random Forest
# ==========================================

tuned_rf = tune_and_evaluate(

    name="Tuned Random Forest",

    estimator=rf_model,

    parameters=rf_params,

    filename="random_forest_tuned.joblib"
)


# ==========================================
# 9. Tune XGBoost
# ==========================================

tuned_xgb = tune_and_evaluate(

    name="Tuned XGBoost",

    estimator=xgb_model,

    parameters=xgb_params,

    filename="xgboost_tuned.joblib"
)


# ==========================================
# 10. Tuned Model Comparison
# ==========================================

comparison = pd.DataFrame(results)

print("\n" + "=" * 60)
print("TUNED MODEL COMPARISON")
print("=" * 60)

print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

comparison.to_csv(
    REPORTS_DIR / "tuned_model_comparison.csv",
    index=False
)


# ==========================================
# 11. Compare With Previous Models
# ==========================================

previous_models = pd.read_csv(
    REPORTS_DIR / "all_models_comparison.csv"
)

final_comparison = pd.concat(
    [
        previous_models,
        comparison
    ],
    ignore_index=True
)

final_comparison = (
    final_comparison.sort_values(
        "Average Precision",
        ascending=False
    ).reset_index(drop=True)
)

print("\n" + "=" * 60)
print("OVERALL MODEL COMPARISON")
print("=" * 60)

display_columns = [
    "Model",
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC AUC",
    "Average Precision",
    "False Positives",
    "False Negatives",
    "True Positives"
]

print(
    final_comparison[
        display_columns
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

final_comparison.to_csv(
    REPORTS_DIR / "tuned_all_models_comparison.csv",
    index=False
)


# ==========================================
# 12. Save Best Hyperparameters
# ==========================================

with open(
    REPORTS_DIR / "best_hyperparameters.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        best_parameters,
        file,
        indent=4
    )

print("\nBest hyperparameters saved!")


# ==========================================
# 13. Save Cross-Validation Results
# ==========================================

all_cv_results = pd.concat(
    cv_tables,
    ignore_index=True
)

all_cv_results.to_csv(
    REPORTS_DIR / "hyperparameter_cv_results.csv",
    index=False
)


# ==========================================
# 14. Cross-Validation Visualization
# ==========================================

plt.figure(figsize=(10, 6))

sns.barplot(
    data=comparison,
    x="Model",
    y="CV Average Precision",
    color="steelblue"
)

plt.title(
    "Best Cross-Validation Average Precision"
)

plt.ylabel("Average Precision")
plt.xlabel("Model")
plt.ylim(0, 1.05)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "tuning_cv_scores.png",
    dpi=300
)

plt.close()


# ==========================================
# 15. Confusion Matrix Visualization
# ==========================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 6)
)

for ax, (name, output) in zip(
    axes,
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

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "tuned_confusion_matrices.png",
    dpi=300
)

plt.close()


# ==========================================
# 16. ROC Curve Comparison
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

plt.title("Tuned Models - ROC Curves")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "tuned_roc_curves.png",
    dpi=300
)

plt.close()


# ==========================================
# 17. Precision-Recall Curves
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

plt.title("Tuned Models - Precision-Recall Curves")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend()

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "tuned_pr_curves.png",
    dpi=300
)

plt.close()


# ==========================================
# 18. Before vs After Tuning
# ==========================================

selected_models = [

    "Random Forest",

    "Weighted Random Forest",

    "XGBoost",

    "Weighted XGBoost",

    "Tuned Random Forest",

    "Tuned XGBoost"
]

before_after = final_comparison[
    final_comparison["Model"].isin(
        selected_models
    )
]

plot_data = before_after.set_index(
    "Model"
)[
    [
        "Precision",
        "Recall",
        "F1 Score",
        "Average Precision"
    ]
]

plot_data.plot(
    kind="barh",
    figsize=(13, 9)
)

plt.title("Model Performance Before and After Tuning")
plt.xlabel("Score")
plt.ylabel("Model")
plt.xlim(0, 1.05)
plt.legend()

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "before_after_tuning.png",
    dpi=300
)

plt.close()


# ==========================================
# 19. Overall Model Ranking
# ==========================================

ranking = final_comparison.sort_values(
    "Average Precision"
)

plt.figure(figsize=(12, 8))

plt.barh(
    ranking["Model"],
    ranking["Average Precision"],
    color="steelblue"
)

plt.title("All Models - Average Precision Ranking")
plt.xlabel("Average Precision")
plt.xlim(0, 1.05)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "final_model_ap_ranking.png",
    dpi=300
)

plt.close()


# ==========================================
# 20. Save Validation Predictions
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
    REPORTS_DIR / "tuned_validation_predictions.csv",
    index=False
)


# ==========================================
# 21. Best Model Candidates
# ==========================================

best_ap = final_comparison.loc[
    final_comparison[
        "Average Precision"
    ].idxmax()
]

best_f1 = final_comparison.loc[
    final_comparison[
        "F1 Score"
    ].idxmax()
]

best_recall = final_comparison.loc[
    final_comparison[
        "Recall"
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


# ==========================================
# 22. Save Summary Report
# ==========================================

summary = f"""
FRAUDLENS-AI
HYPERPARAMETER TUNING REPORT
==================================================

Search Method: RandomizedSearchCV
Cross-Validation: Stratified 3-Fold
Scoring Metric: Average Precision
Candidates Per Model: {N_ITER}
Total CV Fits: {N_ITER * 3 * 2}

Training Samples: {len(X_train)}
Validation Samples: {len(X_val)}

BEST HYPERPARAMETERS
--------------------------------------------------

{json.dumps(best_parameters, indent=4)}

OVERALL MODEL COMPARISON
--------------------------------------------------

{final_comparison.to_string(index=False)}

CLASSIFICATION REPORTS
--------------------------------------------------

{''.join(report_sections)}

BEST CANDIDATES
--------------------------------------------------

Highest Average Precision:
{best_ap['Model']}

Highest F1 Score:
{best_f1['Model']}

Highest Recall:
{best_recall['Model']}

NOTES
--------------------------------------------------

Tuning performed using training data only.
Validation data used for model comparison.
Test dataset remains untouched.
Decision threshold: 0.5
Search space is limited.
Tuning does not guarantee improved performance.
Training Time represents final refit time.
Tuning Time includes search and final refit.
Final model selection is pending.

==================================================
"""

(REPORTS_DIR / "tuning_summary.txt").write_text(
    summary,
    encoding="utf-8"
)


# ==========================================
# 23. Final Output
# ==========================================

print("\n" + "=" * 60)
print("HYPERPARAMETER TUNING COMPLETED!")
print("=" * 60)

print("\nModels saved in:")
print(MODELS_DIR)

print("\nReports saved in:")
print(REPORTS_DIR)

print("\nVisualizations saved in:")
print(FIGURES_DIR)

print("\nNew tuned models: 2")
print("Total models compared: 10")
print("Total cross-validation fits: 36")
print("Total final refits: 2")
print("New visualizations generated: 6")

print("\nNext Phase: Threshold Optimization")
