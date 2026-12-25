
# ==========================================
# FraudLens-AI
# Phase 11: Explainable AI (SHAP)
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import joblib
import json
import time
import hashlib

from pathlib import Path
from datetime import datetime, timezone


# ==========================================
# 1. Project Paths and Configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODELS_DIR = BASE_DIR / "models"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

GLOBAL_SAMPLE_SIZE = 1000

MAX_DISPLAY = 15

ADDITIVITY_TOLERANCE = 1e-6

sns.set_theme(style="whitegrid")

generated_figures = []

print("=" * 60)
print("FRAUDLENS-AI - EXPLAINABLE AI (SHAP)")
print("=" * 60)

print("\nSHAP version:", shap.__version__)


# ==========================================
# 2. Load Final Deployment Bundle
# ==========================================

bundle_path = (
    MODELS_DIR / "fraudlens_model_bundle.joblib"
)

original_bundle_hash = hashlib.sha256(
    bundle_path.read_bytes()
).hexdigest()

bundle = joblib.load(bundle_path)

model = bundle["model"]

scaler = bundle["scaler"]

threshold = float(bundle["threshold"])

score_tolerance = float(
    bundle["score_tolerance"]
)

effective_threshold = (
    threshold - score_tolerance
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

assert list(model.classes_) == [0, 1]

assert list(model.feature_names_in_) == feature_names

assert model.get_params()["n_jobs"] == 1

assert model.n_features_in_ == len(feature_names)

assert effective_threshold == configuration[
    "effective_threshold"
]

print("\nFinal model bundle loaded!")

print("Model:", model_name)

print("Model version:", model_version)

print("Decision threshold:", repr(threshold))

print("Score tolerance:", score_tolerance)

print("Number of features:", len(feature_names))


# ==========================================
# 3. Load Official Test Evaluation Results
# ==========================================

with open(
    REPORTS_DIR / "final_evaluation_results.json",
    "r",
    encoding="utf-8"
) as file:

    evaluation_results = json.load(file)

assert evaluation_results["test_evaluated"] is True

assert evaluation_results[
    "model_bundle_sha256"
] == original_bundle_hash

assert evaluation_results[
    "decision_threshold"
] == threshold

assert evaluation_results[
    "score_tolerance"
] == score_tolerance

official_test_metrics = evaluation_results[
    "test_metrics"
]

print("\nOfficial test evaluation verified!")

print(
    f"Official test precision: "
    f"{official_test_metrics['precision']:.6f}"
)

print(
    f"Official test recall: "
    f"{official_test_metrics['recall']:.6f}"
)

print(
    f"Official test F1 score: "
    f"{official_test_metrics['f1_score']:.6f}"
)


# ==========================================
# 4. Load Validation and Test Data
# ==========================================

X_val = pd.read_csv(
    PROCESSED_DIR / "X_val.csv"
)

y_val = pd.read_csv(
    PROCESSED_DIR / "y_val.csv"
)["Class"]

X_test = pd.read_csv(
    PROCESSED_DIR / "X_test.csv"
)

y_test = pd.read_csv(
    PROCESSED_DIR / "y_test.csv"
)["Class"]

for X, y in [
    (X_val, y_val),
    (X_test, y_test)
]:

    assert len(X) == len(y)

    assert list(X.columns) == feature_names

    assert np.isfinite(X.to_numpy()).all()

    assert set(y.unique()) == {0, 1}

print("\nDatasets loaded successfully!")

print("Validation shape:", X_val.shape)

print("Test shape:", X_test.shape)

# Both datasets are already preprocessed.
# Do not apply RobustScaler again.


# ==========================================
# 5. Load and Verify Test Predictions
# ==========================================

test_results = pd.read_csv(
    REPORTS_DIR / "final_test_predictions.csv"
)

assert len(test_results) == len(X_test)

assert np.array_equal(
    test_results["Transaction_Index"].to_numpy(),
    np.arange(len(X_test))
)

assert np.array_equal(
    test_results["Actual_Class"].to_numpy(),
    y_test.to_numpy()
)

current_test_scores = model.predict_proba(
    X_test
)[:, 1].astype(np.float64)

current_test_predictions = (
    current_test_scores >= effective_threshold
).astype(int)

assert np.allclose(
    current_test_scores,
    test_results["Fraud_Score"].to_numpy(),
    rtol=0,
    atol=1e-12
)

assert np.array_equal(
    current_test_predictions,
    test_results["Predicted_Class"].to_numpy()
)

expected_outcomes = np.select(
    [
        (y_test == 0) & (current_test_predictions == 0),
        (y_test == 0) & (current_test_predictions == 1),
        (y_test == 1) & (current_test_predictions == 0),
        (y_test == 1) & (current_test_predictions == 1)
    ],
    [
        "True Negative",
        "False Positive",
        "False Negative",
        "True Positive"
    ],
    default="Unknown"
)

assert np.array_equal(
    expected_outcomes,
    test_results["Outcome"].to_numpy()
)

print("\nOriginal test predictions verified!")

print("\nTest outcome distribution:")

print(
    test_results["Outcome"].value_counts()
)


# ==========================================
# 6. Prepare Global Explanation Sample
# ==========================================

# Use a random validation sample to preserve
# the natural class distribution in expectation.

sample_size = min(
    GLOBAL_SAMPLE_SIZE,
    len(X_val)
)

X_global = X_val.sample(
    n=sample_size,
    random_state=RANDOM_STATE
).copy()

y_global = y_val.loc[
    X_global.index
].copy()

print("\n--- Global Explanation Sample ---")

print("Sample size:", len(X_global))

print(
    "Legitimate samples:",
    int((y_global == 0).sum())
)

print(
    "Fraud samples:",
    int((y_global == 1).sum())
)

print(
    "Sampling method: Random validation sample"
)


# ==========================================
# 7. Initialize SHAP TreeExplainer
# ==========================================

print("\nInitializing SHAP TreeExplainer...")

start_time = time.perf_counter()

explainer = shap.TreeExplainer(
    model,
    feature_perturbation="tree_path_dependent",
    model_output="raw"
)

initialization_time = (
    time.perf_counter() - start_time
)

print("TreeExplainer initialized successfully!")

print(
    f"Initialization time: "
    f"{initialization_time:.6f} seconds"
)

print(
    "Explainer expected values:",
    explainer.expected_value
)


# ==========================================
# 8. SHAP Compatibility Helper
# ==========================================

def explain_fraud_class(X):

    """
    Calculate SHAP values for Class 1 (Fraud).

    Supports modern multi-output SHAP arrays
    and older list-based SHAP outputs.
    """

    fraud_class_index = list(
        model.classes_
    ).index(1)

    raw_values = explainer.shap_values(
        X,
        check_additivity=True
    )

    expected_values = np.asarray(
        explainer.expected_value,
        dtype=np.float64
    ).reshape(-1)

    if isinstance(raw_values, list):

        fraud_values = np.asarray(
            raw_values[fraud_class_index],
            dtype=np.float64
        )

    else:

        raw_values = np.asarray(
            raw_values,
            dtype=np.float64
        )

        if raw_values.ndim == 3:

            # Modern SHAP output:
            # samples x features x classes

            assert raw_values.shape == (
                len(X),
                len(feature_names),
                len(model.classes_)
            )

            fraud_values = raw_values[
                :, :, fraud_class_index
            ]

        else:

            raise ValueError(
                "Unexpected SHAP output shape: "
                f"{raw_values.shape}"
            )

    assert len(expected_values) == len(
        model.classes_
    )

    base_value = float(
        expected_values[fraud_class_index]
    )

    assert fraud_values.shape == (
        len(X),
        len(feature_names)
    )

    assert np.isfinite(fraud_values).all()

    assert np.isfinite(base_value)

    explanation = shap.Explanation(

        values=fraud_values,

        base_values=np.full(
            len(X),
            base_value
        ),

        data=X.to_numpy(),

        feature_names=feature_names
    )

    return explanation, base_value


# ==========================================
# 9. SHAP Additivity Verification
# ==========================================

def verify_additivity(X, explanation):

    model_scores = model.predict_proba(
        X
    )[:, 1].astype(np.float64)

    reconstructed_scores = (

        explanation.base_values +

        explanation.values.sum(axis=1)
    )

    errors = np.abs(
        model_scores - reconstructed_scores
    )

    maximum_error = float(
        errors.max()
    )

    mean_error = float(
        errors.mean()
    )

    assert np.allclose(

        model_scores,

        reconstructed_scores,

        rtol=0,

        atol=ADDITIVITY_TOLERANCE

    ), (
        "SHAP additivity verification failed. "
        f"Maximum error: {maximum_error}"
    )

    return {

        "maximum_error": maximum_error,

        "mean_error": mean_error,

        "verification_status": "PASSED"
    }


# ==========================================
# 10. Calculate Global SHAP Values
# ==========================================

print("\nCalculating global SHAP values...")

print(
    "Please wait. TreeSHAP computation "
    "may take some time."
)

start_time = time.perf_counter()

global_explanation, base_value = (
    explain_fraud_class(X_global)
)

global_shap_time = (
    time.perf_counter() - start_time
)

global_shap_values = global_explanation.values

print("\nGlobal SHAP calculation completed!")

print(
    "SHAP values shape:",
    global_shap_values.shape
)

print(
    f"Baseline fraud score: "
    f"{base_value:.10f}"
)

print(
    f"SHAP calculation time: "
    f"{global_shap_time:.6f} seconds"
)

global_verification = verify_additivity(
    X_global,
    global_explanation
)

print("\nGlobal SHAP additivity verified!")

print(
    "Maximum reconstruction error:",
    f"{global_verification['maximum_error']:.16e}"
)


# ==========================================
# 11. Global SHAP Feature Importance
# ==========================================

mean_absolute_shap = np.abs(
    global_shap_values
).mean(axis=0)

mean_signed_shap = global_shap_values.mean(
    axis=0
)

total_importance = mean_absolute_shap.sum()

importance_df = pd.DataFrame({

    "Feature": feature_names,

    "Mean_Absolute_SHAP": mean_absolute_shap,

    "Mean_Signed_SHAP": mean_signed_shap,

    "Maximum_Absolute_SHAP": np.abs(
        global_shap_values
    ).max(axis=0),

    "Random_Forest_Importance":
        model.feature_importances_
})

if total_importance > 0:

    importance_df["Relative_Importance_Percent"] = (

        importance_df["Mean_Absolute_SHAP"] /

        total_importance * 100
    )

else:

    importance_df["Relative_Importance_Percent"] = 0.0

importance_df = importance_df.sort_values(

    "Mean_Absolute_SHAP",

    ascending=False

).reset_index(drop=True)

importance_df.insert(

    0,

    "Rank",

    np.arange(1, len(importance_df) + 1)
)

importance_df.to_csv(

    REPORTS_DIR / "shap_global_importance.csv",

    index=False
)

print("\n" + "=" * 60)
print("GLOBAL SHAP FEATURE IMPORTANCE")
print("=" * 60)

print(

    importance_df.head(15).to_string(

        index=False,

        float_format=lambda x: f"{x:.8f}"
    )
)

top_features = importance_df[
    "Feature"
].head(3).tolist()

print("\nTop three influential features:")

print(top_features)


# ==========================================
# 12. Save Global SHAP Values
# ==========================================

global_shap_df = pd.DataFrame(

    global_shap_values,

    columns=[
        f"SHAP_{feature}"
        for feature in feature_names
    ]
)

global_shap_df.insert(

    0,

    "Validation_Index",

    X_global.index.to_numpy()
)

global_shap_df["Actual_Class"] = (
    y_global.to_numpy()
)

global_shap_df["Base_Value"] = base_value

global_shap_df["Fraud_Score"] = (
    model.predict_proba(X_global)[:, 1]
)

global_shap_df["Reconstructed_Score"] = (

    base_value +

    global_shap_values.sum(axis=1)
)

global_shap_df.to_csv(

    REPORTS_DIR / "shap_global_values.csv",

    index=False,

    float_format="%.17g"
)

print("\nGlobal SHAP values saved!")


# ==========================================
# 13. Visualization Helper
# ==========================================

def save_figure(filename):

    plt.tight_layout()

    plt.savefig(

        FIGURES_DIR / filename,

        dpi=300,

        bbox_inches="tight"
    )

    plt.close("all")

    generated_figures.append(filename)

    print("Saved:", filename)


print("\nGenerating SHAP visualizations...")


# ==========================================
# 14. Visualization 1: Global Importance
# ==========================================

shap.plots.bar(

    global_explanation,

    max_display=MAX_DISPLAY,

    show=False
)

plt.title(
    "FraudLens-AI - Global SHAP Importance"
)

save_figure(
    "shap_global_importance.png"
)


# ==========================================
# 15. Visualization 2: Beeswarm Plot
# ==========================================

shap.plots.beeswarm(

    global_explanation,

    max_display=MAX_DISPLAY,

    show=False
)

plt.title(
    "FraudLens-AI - SHAP Summary"
)

save_figure(
    "shap_beeswarm_summary.png"
)


# ==========================================
# 16. Visualizations 3-5: Dependence Plots
# ==========================================

for feature in top_features:

    feature_index = feature_names.index(
        feature
    )

    plt.figure(figsize=(9, 6))

    plt.scatter(

        X_global[feature].to_numpy(),

        global_shap_values[:, feature_index],

        alpha=0.5,

        s=20,

        color="steelblue"
    )

    plt.axhline(

        y=0,

        color="gray",

        linestyle="--"
    )

    plt.title(
        f"SHAP Dependence - {feature}"
    )

    plt.xlabel(
        f"{feature} (Model Input Value)"
    )

    plt.ylabel(
        "SHAP Contribution to Fraud Score"
    )

    save_figure(

        f"shap_dependence_{feature}.png"
    )


# ==========================================
# 17. Select Individual Test Transactions
# ==========================================

# These cases are selected for illustration.
# They are not a representative test sample.

case_selection_rules = {

    "True Positive": (
        "Fraud_Score",
        False
    ),

    "True Negative": (
        "Fraud_Score",
        True
    ),

    "False Positive": (
        "Fraud_Score",
        False
    ),

    "False Negative": (
        "Amount",
        False
    )
}

selected_cases = []

for outcome, rule in case_selection_rules.items():

    sort_column, ascending = rule

    matching_cases = test_results[

        test_results["Outcome"] == outcome
    ]

    if matching_cases.empty:

        print(
            f"No {outcome} transactions available."
        )

        continue

    selected_case = matching_cases.sort_values(

        sort_column,

        ascending=ascending,

        kind="stable"

    ).iloc[0]

    selected_cases.append({

        "outcome": outcome,

        "transaction_index": int(
            selected_case["Transaction_Index"]
        ),

        "amount": float(
            selected_case["Amount"]
        ),

        "actual_class": int(
            selected_case["Actual_Class"]
        ),

        "predicted_class": int(
            selected_case["Predicted_Class"]
        ),

        "fraud_score": float(
            selected_case["Fraud_Score"]
        ),

        "selection_rule": (
            f"{sort_column}, "
            f"{'ascending' if ascending else 'descending'}"
        )
    })

print("\n" + "=" * 60)
print("SELECTED TRANSACTIONS FOR LOCAL EXPLANATION")
print("=" * 60)

for case in selected_cases:

    print("\nOutcome:", case["outcome"])

    print(
        "Transaction index:",
        case["transaction_index"]
    )

    print(
        f"Amount: {case['amount']:,.2f}"
    )

    print(
        f"Fraud score: {case['fraud_score']:.10f}"
    )

assert len(selected_cases) > 0


# ==========================================
# 18. Calculate Local SHAP Explanations
# ==========================================

case_indices = [

    case["transaction_index"]

    for case in selected_cases
]

X_local = X_test.iloc[
    case_indices
].copy()

print("\nCalculating local SHAP explanations...")

start_time = time.perf_counter()

local_explanation, local_base_value = (
    explain_fraud_class(X_local)
)

local_shap_time = (
    time.perf_counter() - start_time
)

local_verification = verify_additivity(

    X_local,

    local_explanation
)

assert np.isclose(

    local_base_value,

    base_value,

    rtol=0,

    atol=ADDITIVITY_TOLERANCE
)

print("Local SHAP explanations completed!")

print("Local SHAP additivity verified!")

print(
    "Maximum reconstruction error:",
    f"{local_verification['maximum_error']:.16e}"
)

print(
    f"Local explanation time: "
    f"{local_shap_time:.6f} seconds"
)


# ==========================================
# 19. Local Explanation Reports
# ==========================================

local_report_rows = []

case_summaries = []

for position, case in enumerate(selected_cases):

    outcome = case["outcome"]

    transaction_index = case[
        "transaction_index"
    ]

    fraud_score = float(

        model.predict_proba(

            X_local.iloc[[position]]

        )[0, 1]
    )

    assert np.isclose(

        fraud_score,

        case["fraud_score"],

        rtol=0,

        atol=1e-12
    )

    assert int(
        fraud_score >= effective_threshold
    ) == case["predicted_class"]

    contributions = local_explanation.values[
        position
    ]

    reconstructed_score = float(

        local_base_value +

        contributions.sum()
    )

    feature_df = pd.DataFrame({

        "Feature": feature_names,

        "Model_Input_Value":

            X_local.iloc[position].to_numpy(),

        "SHAP_Value": contributions
    })

    feature_df["Absolute_SHAP"] = np.abs(
        feature_df["SHAP_Value"]
    )

    feature_df["Contribution_Direction"] = (
        np.select(
            [
                feature_df["SHAP_Value"] > 0,
                feature_df["SHAP_Value"] < 0
            ],
            [
                "Increases Fraud Score",
                "Decreases Fraud Score"
            ],
            default="No Contribution"
        )
    )

    feature_df = feature_df.sort_values(

        "Absolute_SHAP",

        ascending=False

    ).reset_index(drop=True)

    feature_df.insert(

        0,

        "Rank",

        np.arange(1, len(feature_df) + 1)
    )

    feature_df.insert(

        0,

        "Transaction_Index",

        transaction_index
    )

    feature_df.insert(

        0,

        "Outcome",

        outcome
    )

    local_report_rows.append(feature_df)

    positive_features = feature_df[

        feature_df["SHAP_Value"] > 0

    ].sort_values(

        "SHAP_Value",

        ascending=False

    ).head(5)

    negative_features = feature_df[

        feature_df["SHAP_Value"] < 0

    ].sort_values(

        "SHAP_Value",

        ascending=True

    ).head(5)

    print("\n" + "=" * 60)

    print(
        "LOCAL EXPLANATION:",
        outcome.upper()
    )

    print("=" * 60)

    print(
        "Transaction index:",
        transaction_index
    )

    print(
        f"Amount: {case['amount']:,.2f}"
    )

    print(
        "Actual class:",
        case["actual_class"]
    )

    print(
        "Predicted class:",
        case["predicted_class"]
    )

    print(
        f"Baseline score: "
        f"{local_base_value:.10f}"
    )

    print(
        f"Total SHAP contribution: "
        f"{contributions.sum():.10f}"
    )

    print(
        f"Reconstructed score: "
        f"{reconstructed_score:.10f}"
    )

    print(
        f"Model fraud score: "
        f"{fraud_score:.10f}"
    )

    print(
        f"Effective threshold: "
        f"{effective_threshold:.10f}"
    )

    print("\nTop influential features:")

    print(

        feature_df[

            [
                "Feature",
                "Model_Input_Value",
                "SHAP_Value",
                "Contribution_Direction"
            ]

        ].head(10).to_string(

            index=False,

            float_format=lambda x: f"{x:.8f}"
        )
    )

    print("\nFeatures increasing fraud score:")

    print(

        positive_features[

            ["Feature", "SHAP_Value"]

        ].to_string(index=False)
    )

    print("\nFeatures decreasing fraud score:")

    print(

        negative_features[

            ["Feature", "SHAP_Value"]

        ].to_string(index=False)
    )

    case_summary = {

        **case,

        "base_value": local_base_value,

        "total_shap_contribution": float(
            contributions.sum()
        ),

        "reconstructed_score":
            reconstructed_score,

        "additivity_error": abs(

            reconstructed_score -

            fraud_score
        ),

        "effective_threshold":
            effective_threshold,

        "top_positive_features":

            positive_features[

                ["Feature", "SHAP_Value"]

            ].to_dict(orient="records"),

        "top_negative_features":

            negative_features[

                ["Feature", "SHAP_Value"]

            ].to_dict(orient="records"),

        "top_influential_features":

            feature_df[

                [
                    "Feature",
                    "Model_Input_Value",
                    "SHAP_Value",
                    "Contribution_Direction"
                ]

            ].head(10).to_dict(orient="records")
    }

    case_summaries.append(case_summary)

    # ======================================
    # 20. Local Waterfall Visualization
    # ======================================

    safe_name = outcome.lower().replace(
        " ",
        "_"
    )

    shap.plots.waterfall(

        local_explanation[position],

        max_display=12,

        show=False
    )

    plt.title(

        f"{outcome} - Transaction "
        f"{transaction_index}"
    )

    save_figure(

        f"shap_waterfall_{safe_name}.png"
    )


# ==========================================
# 21. Save Local Explanation Data
# ==========================================

local_explanations_df = pd.concat(

    local_report_rows,

    ignore_index=True
)

local_explanations_df.to_csv(

    REPORTS_DIR / "shap_local_explanations.csv",

    index=False,

    float_format="%.17g"
)

pd.DataFrame(selected_cases).to_csv(

    REPORTS_DIR / "shap_selected_transactions.csv",

    index=False
)

with open(

    REPORTS_DIR / "shap_case_explanations.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        case_summaries,

        file,

        indent=4,

        allow_nan=False
    )

print("\nLocal explanation reports saved!")


# ==========================================
# 22. High-Value Missed Fraud Investigation
# ==========================================

missed_fraud_cases = [

    case

    for case in case_summaries

    if case["outcome"] == "False Negative"
]

if missed_fraud_cases:

    missed_case = missed_fraud_cases[0]

    print("\n" + "=" * 60)

    print("HIGH-VALUE MISSED FRAUD INVESTIGATION")

    print("=" * 60)

    print(

        "Transaction index:",

        missed_case["transaction_index"]
    )

    print(

        f"Missed fraud amount: "

        f"{missed_case['amount']:,.2f}"
    )

    print(

        f"Model fraud score: "

        f"{missed_case['fraud_score']:.10f}"
    )

    print(

        f"Decision boundary: "

        f"{effective_threshold:.10f}"
    )

    print(

        f"Baseline score: "

        f"{missed_case['base_value']:.10f}"
    )

    print("\nMain score-decreasing features:")

    for feature in missed_case[
        "top_negative_features"
    ]:

        print(

            f"{feature['Feature']}: "

            f"{feature['SHAP_Value']:.10f}"
        )

    print("\nMain score-increasing features:")

    for feature in missed_case[
        "top_positive_features"
    ]:

        print(

            f"{feature['Feature']}: "

            f"{feature['SHAP_Value']:.10f}"
        )

    missed_fraud_report = f"""
FRAUDLENS-AI
HIGH-VALUE MISSED FRAUD INVESTIGATION
==================================================

{json.dumps(missed_case, indent=4)}

INTERPRETATION
--------------------------------------------------

This transaction was fraudulent according to
the dataset label but was classified as legitimate.

Its model fraud score was below the locked
effective decision threshold.

Positive SHAP values increased the model score.

Negative SHAP values decreased the model score.

SHAP explains model behavior, not the real-world
cause of the fraudulent transaction.

V1-V28 are anonymized PCA components.
Their original business meanings are unavailable.

The model and threshold remain unchanged.

==================================================
"""

    (

        REPORTS_DIR /
        "shap_missed_fraud_investigation.txt"

    ).write_text(

        missed_fraud_report,

        encoding="utf-8"
    )

    print("\nMissed fraud investigation saved!")


# ==========================================
# 23. Save Dashboard-Ready Explanation Data
# ==========================================

dashboard_data = {

    "project_name": "FraudLens-AI",

    "model_name": model_name,

    "model_version": model_version,

    "model_bundle_sha256":
        original_bundle_hash,

    "shap_version": shap.__version__,

    "explainer_type": "TreeExplainer",

    "feature_perturbation":
        "tree_path_dependent",

    "explained_class": 1,

    "explained_class_label": "Fraud",

    "explained_output": "Model fraud score",

    "base_value": base_value,

    "decision_threshold": threshold,

    "score_tolerance": score_tolerance,

    "effective_threshold":
        effective_threshold,

    "global_sample_size": len(X_global),

    "global_sample_source": "Validation",

    "global_sampling_method":
        "Random sampling without replacement",

    "global_sample_fraud_count": int(
        (y_global == 1).sum()
    ),

    "global_sample_legitimate_count": int(
        (y_global == 0).sum()
    ),

    "top_features":

        importance_df.head(15).to_dict(
            orient="records"
        ),

    "local_explanations": case_summaries,

    "global_additivity_verification":
        global_verification,

    "local_additivity_verification":
        local_verification,

    "shap_initialization_seconds":
        float(initialization_time),

    "global_shap_seconds":
        float(global_shap_time),

    "local_shap_seconds":
        float(local_shap_time),

    "official_test_metrics":
        official_test_metrics,

    "score_calibrated": False,

    "model_retrained": False,

    "threshold_changed": False,

    "generated_figures": generated_figures,

    "created_at_utc": datetime.now(

        timezone.utc

    ).isoformat()
}

with open(

    REPORTS_DIR / "shap_dashboard_data.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        dashboard_data,

        file,

        indent=4,

        allow_nan=False
    )

print("\nDashboard-ready SHAP data saved!")


# ==========================================
# 24. Verify Model Artifact Integrity
# ==========================================

final_bundle_hash = hashlib.sha256(

    bundle_path.read_bytes()

).hexdigest()

assert final_bundle_hash == original_bundle_hash

assert bundle["threshold"] == threshold

assert bundle["score_tolerance"] == score_tolerance

print("\nModel artifact integrity verified!")

print("Original deployment bundle unchanged.")

print("Official test metrics unchanged.")


# ==========================================
# 25. Save SHAP Summary Report
# ==========================================

summary = f"""
FRAUDLENS-AI
EXPLAINABLE AI REPORT
==================================================

MODEL INFORMATION
--------------------------------------------------

Model: {model_name}

Version: {model_version}

SHAP Version: {shap.__version__}

Explainer: TreeExplainer

Feature Perturbation: tree_path_dependent

Explained Class: Fraud (Class 1)

Decision Threshold: {threshold}

Score Tolerance: {score_tolerance}

Effective Threshold: {effective_threshold}

GLOBAL EXPLANATION
--------------------------------------------------

Validation Sample Size: {len(X_global)}

Legitimate Samples: {int((y_global == 0).sum())}

Fraud Samples: {int((y_global == 1).sum())}

Baseline Fraud Score: {base_value}

SHAP Values Shape: {global_shap_values.shape}

TOP GLOBAL FEATURES
--------------------------------------------------

{importance_df.head(15).to_string(index=False)}

LOCAL EXPLANATIONS
--------------------------------------------------

{json.dumps(case_summaries, indent=4)}

ADDITIVITY VERIFICATION
--------------------------------------------------

Global Verification:

{json.dumps(global_verification, indent=4)}

Local Verification:

{json.dumps(local_verification, indent=4)}

PERFORMANCE
--------------------------------------------------

Initialization Seconds: {initialization_time}

Global SHAP Seconds: {global_shap_time}

Local SHAP Seconds: {local_shap_time}

MODEL INTEGRITY
--------------------------------------------------

Model SHA-256:

{original_bundle_hash}

Model Retrained: NO

Threshold Changed: NO

Model Artifact Modified: NO

Official Test Metrics Changed: NO

VISUALIZATIONS
--------------------------------------------------

{chr(10).join(generated_figures)}

LIMITATIONS
--------------------------------------------------

Global SHAP importance is estimated from a
random validation sample of 1000 transactions
or fewer if the dataset is smaller.

Because fraud is rare, the sample may contain
very few or no fraudulent transactions.

Local test cases were deliberately selected
for illustration and are not representative.

SHAP contributions explain the model score,
not the real-world cause of fraud.

V1-V28 are anonymized PCA components.

Time and Amount are scaled model inputs in
the SHAP plots and feature contribution tables.

Transaction amounts in case summaries are
reported in original dataset units.

Tree-path-dependent SHAP uses training path
statistics as its reference distribution.

Model scores are not calibrated probabilities.

Test error explanations must not be used to
optimize the locked model or threshold.

Production banking readiness has not been
established.

==================================================
"""

(

    REPORTS_DIR / "shap_summary.txt"

).write_text(

    summary,

    encoding="utf-8"
)

print("Complete SHAP summary report saved!")


# ==========================================
# 26. Final Output
# ==========================================

print("\n" + "=" * 60)

print("EXPLAINABLE AI (SHAP) COMPLETED!")

print("=" * 60)

print("\nModel:", model_name)

print("Model version:", model_version)

print("SHAP version:", shap.__version__)

print("Global sample size:", len(X_global))

print("Number of features:", len(feature_names))

print(

    f"Baseline fraud score: "

    f"{base_value:.10f}"
)

print("\nTop five influential features:")

for _, row in importance_df.head(5).iterrows():

    print(

        f"{int(row['Rank'])}. "

        f"{row['Feature']}: "

        f"{row['Mean_Absolute_SHAP']:.8f}"
    )

print(

    "\nIndividual transactions explained:",

    len(selected_cases)
)

print("\nGlobal additivity verification: PASSED")

print("Local additivity verification: PASSED")

print(

    "Global maximum reconstruction error:",

    f"{global_verification['maximum_error']:.16e}"
)

print(

    "Local maximum reconstruction error:",

    f"{local_verification['maximum_error']:.16e}"
)

print(

    "\nNew visualizations generated:",

    len(generated_figures)
)

print("\nModel retrained: NO")

print("Threshold changed: NO")

print("Model integrity: VERIFIED")

print("Official test results: UNCHANGED")

print("\nReports saved in:")

print(REPORTS_DIR)

print("\nVisualizations saved in:")

print(FIGURES_DIR)

print("\nNext Phase: FastAPI Backend Development")
