
# ==========================================
# FraudLens-AI
# Phase 9: Final Model Selection
# Corrected Version
# ==========================================

import pandas as pd
import numpy as np
import joblib
import json
import platform
import sklearn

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
    classification_report
)


# ==========================================
# 1. Project Paths and Configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

SELECTED_STRATEGY = "Minimum 80% Recall"

MODEL_VERSION = "1.0.0"

MIN_RECALL = 0.80

SCORE_TOLERANCE = 1e-12


print("=" * 60)
print("FRAUDLENS-AI - FINAL MODEL SELECTION")
print("Corrected Version")
print("=" * 60)


# ==========================================
# 2. Stable Prediction Function
# ==========================================

def classify_scores(scores, threshold, tolerance):

    scores = np.asarray(scores, dtype=np.float64)

    if not np.isfinite(scores).all():

        raise ValueError(
            "Non-finite fraud scores detected."
        )

    return (
        scores >= threshold - tolerance
    ).astype(int)


# ==========================================
# 3. Load Optimized Candidates
# ==========================================

candidate_path = (
    REPORTS_DIR /
    "optimized_model_candidates.json"
)

with open(
    candidate_path,
    "r",
    encoding="utf-8"
) as file:

    candidates = json.load(file)

print("\nOptimized candidates loaded!")

for strategy, candidate in candidates.items():

    print(f"\nStrategy: {strategy}")

    print(
        "Model:",
        candidate["model_name"]
    )

    print(
        "Threshold:",
        candidate["threshold"]
    )

    print(
        f"Precision: "
        f"{candidate['precision']:.6f}"
    )

    print(
        f"Recall: "
        f"{candidate['recall']:.6f}"
    )

    print(
        f"F1 Score: "
        f"{candidate['f1_score']:.6f}"
    )


# ==========================================
# 4. Select Final Candidate
# ==========================================

selected = candidates[SELECTED_STRATEGY]

model_name = selected["model_name"]

model_filename = selected["model_file"]

threshold = float(
    selected["threshold"]
)

assert 0 <= threshold <= 1

assert selected["recall"] >= MIN_RECALL

print("\n" + "=" * 60)
print("SELECTED FINAL MODEL")
print("=" * 60)

print("\nSelection strategy:", SELECTED_STRATEGY)

print("Model:", model_name)

print("Source model:", model_filename)

print("Model version:", MODEL_VERSION)

print("Decision threshold:", repr(threshold))

print("Score tolerance:", SCORE_TOLERANCE)

print(
    "Effective decision boundary:",
    repr(threshold - SCORE_TOLERANCE)
)


# ==========================================
# 5. Load Model and Preprocessing Artifacts
# ==========================================

model = joblib.load(
    MODELS_DIR / model_filename
)

# Disable parallel prediction to ensure
# consistent floating-point calculation order.

if "n_jobs" in model.get_params():

    model.set_params(n_jobs=1)

    print(
        "\nSingle-threaded prediction enabled!"
    )

scaler = joblib.load(
    MODELS_DIR / "robust_scaler.joblib"
)

metadata = joblib.load(
    MODELS_DIR / "preprocessing_metadata.joblib"
)

feature_names = list(
    metadata["feature_names"]
)

scaled_columns = list(
    metadata["scaled_columns"]
)

print("\nModel loaded successfully!")

print("RobustScaler loaded successfully!")

print("Preprocessing metadata loaded!")

print(
    "\nNumber of features:",
    len(feature_names)
)

print("Scaled columns:", scaled_columns)

print("\nExpected feature order:")

print(feature_names)


# ==========================================
# 6. Verify Model Compatibility
# ==========================================

assert list(model.classes_) == [0, 1]

assert model.n_features_in_ == len(
    feature_names
)

if hasattr(model, "feature_names_in_"):

    assert list(model.feature_names_in_) == (
        feature_names
    )

if hasattr(scaler, "feature_names_in_"):

    assert list(scaler.feature_names_in_) == (
        scaled_columns
    )

assert scaler.n_features_in_ == len(
    scaled_columns
)

assert all(
    column in feature_names
    for column in scaled_columns
)

print(
    "\nModel and scaler compatibility verified!"
)


# ==========================================
# 7. Load Validation Dataset
# ==========================================

X_val = pd.read_csv(
    PROCESSED_DIR / "X_val.csv"
)

y_val = pd.read_csv(
    PROCESSED_DIR / "y_val.csv"
)["Class"]

assert len(X_val) == len(y_val)

assert list(X_val.columns) == feature_names

assert np.isfinite(
    X_val.to_numpy()
).all()

assert set(y_val.unique()) == {0, 1}

print("\nValidation data loaded!")

print("Validation shape:", X_val.shape)

print(
    "Legitimate transactions:",
    int((y_val == 0).sum())
)

print(
    "Fraud transactions:",
    int((y_val == 1).sum())
)

# Validation features are already scaled.
# Do not apply RobustScaler again.
# Test dataset remains untouched.


# ==========================================
# 8. Generate Final Validation Predictions
# ==========================================

fraud_scores = model.predict_proba(
    X_val
)[:, 1].astype(np.float64)

assert np.isfinite(fraud_scores).all()

assert (
    (fraud_scores >= 0) &
    (fraud_scores <= 1)
).all()

# Apply stable threshold comparison.

predictions = classify_scores(
    fraud_scores,
    threshold,
    SCORE_TOLERANCE
)

# Check prediction repeatability.

repeated_scores = model.predict_proba(
    X_val
)[:, 1].astype(np.float64)

repeated_predictions = classify_scores(
    repeated_scores,
    threshold,
    SCORE_TOLERANCE
)

assert np.allclose(
    fraud_scores,
    repeated_scores,
    rtol=0,
    atol=SCORE_TOLERANCE
), "Repeated prediction score mismatch."

assert np.array_equal(
    predictions,
    repeated_predictions
), "Repeated classification mismatch."

print("\nPrediction repeatability check passed!")

cm = confusion_matrix(
    y_val,
    predictions,
    labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()


# ==========================================
# 9. Calculate Final Validation Metrics
# ==========================================

metrics = {

    "accuracy": float(
        accuracy_score(
            y_val,
            predictions
        )
    ),

    "precision": float(
        precision_score(
            y_val,
            predictions,
            zero_division=0
        )
    ),

    "recall": float(
        recall_score(
            y_val,
            predictions,
            zero_division=0
        )
    ),

    "f1_score": float(
        f1_score(
            y_val,
            predictions,
            zero_division=0
        )
    ),

    "f2_score": float(
        fbeta_score(
            y_val,
            predictions,
            beta=2,
            zero_division=0
        )
    ),

    "roc_auc": float(
        roc_auc_score(
            y_val,
            fraud_scores
        )
    ),

    "average_precision": float(
        average_precision_score(
            y_val,
            fraud_scores
        )
    ),

    "true_negatives": int(tn),

    "false_positives": int(fp),

    "false_negatives": int(fn),

    "true_positives": int(tp),

    "validation_samples": len(y_val)
}


# ==========================================
# 10. Verify Previous Optimization Results
# ==========================================

for key in [

    "precision",
    "recall",
    "f1_score",
    "f2_score"

]:

    assert np.isclose(

        metrics[key],

        selected[key],

        rtol=0,

        atol=1e-10

    ), (
        f"Metric mismatch: {key}. "
        f"Expected: {selected[key]}, "
        f"Actual: {metrics[key]}"
    )

for key in [

    "false_positives",
    "false_negatives",
    "true_positives"

]:

    assert metrics[key] == selected[key], (

        f"Count mismatch: {key}. "
        f"Expected: {selected[key]}, "
        f"Actual: {metrics[key]}"
    )

assert metrics["recall"] >= MIN_RECALL

print(
    "\nPrevious optimization results verified!"
)


# ==========================================
# 11. Display Final Validation Results
# ==========================================

print("\n" + "=" * 60)
print("FINAL MODEL VALIDATION RESULTS")
print("=" * 60)

for key, value in metrics.items():

    if isinstance(value, float):

        print(f"{key}: {value:.6f}")

    else:

        print(f"{key}: {value}")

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

print("\nClassification Report:")

print(report)

print("\nConfusion Matrix:")

print(cm)


# ==========================================
# 12. Create Final Model Configuration
# ==========================================

configuration = {

    "project_name": "FraudLens-AI",

    "model_version": MODEL_VERSION,

    "model_name": model_name,

    "source_model_file": model_filename,

    "selection_strategy": SELECTED_STRATEGY,

    "decision_threshold": threshold,

    "score_tolerance": SCORE_TOLERANCE,

    "effective_threshold": (
        threshold - SCORE_TOLERANCE
    ),

    "decision_rule": (
        "Fraud if score >= "
        "decision_threshold - score_tolerance"
    ),

    "prediction_n_jobs": (
        model.get_params().get("n_jobs")
    ),

    "minimum_validation_recall": MIN_RECALL,

    "number_of_features": len(feature_names),

    "feature_names": feature_names,

    "scaled_columns": scaled_columns,

    "target_column": "Class",

    "class_labels": {

        "0": "Legitimate",

        "1": "Fraud"
    },

    "validation_metrics": metrics,

    "score_calibrated": False,

    "test_evaluated": False,

    "python_version": platform.python_version(),

    "scikit_learn_version": sklearn.__version__,

    "numpy_version": np.__version__,

    "pandas_version": pd.__version__,

    "joblib_version": joblib.__version__,

    "created_at_utc": datetime.now(
        timezone.utc
    ).isoformat()
}


# ==========================================
# 13. Create Deployment Model Bundle
# ==========================================

model_bundle = {

    "model": model,

    "scaler": scaler,

    "threshold": threshold,

    "score_tolerance": SCORE_TOLERANCE,

    "feature_names": feature_names,

    "scaled_columns": scaled_columns,

    "configuration": configuration
}

bundle_path = (
    MODELS_DIR /
    "fraudlens_model_bundle.joblib"
)

# Save temporary bundle first.
# Publish only after verification succeeds.

temporary_bundle_path = (
    MODELS_DIR /
    "fraudlens_model_bundle.tmp.joblib"
)

joblib.dump(

    model_bundle,

    temporary_bundle_path,

    compress=3
)

print("\nTemporary deployment bundle saved!")


# ==========================================
# 14. Verify Saved Model Bundle
# ==========================================

print("\n--- Verifying Saved Model Bundle ---")

loaded_bundle = joblib.load(
    temporary_bundle_path
)

loaded_model = loaded_bundle["model"]

loaded_threshold = float(
    loaded_bundle["threshold"]
)

loaded_tolerance = float(
    loaded_bundle["score_tolerance"]
)

# Verify configuration consistency.

assert loaded_threshold == threshold

assert loaded_tolerance == SCORE_TOLERANCE

assert loaded_bundle["feature_names"] == (
    feature_names
)

assert loaded_bundle["scaled_columns"] == (
    scaled_columns
)

assert loaded_bundle["configuration"] == (
    configuration
)

assert list(loaded_model.classes_) == [0, 1]

if "n_jobs" in loaded_model.get_params():

    assert loaded_model.get_params()["n_jobs"] == 1

loaded_scores = loaded_model.predict_proba(
    X_val
)[:, 1].astype(np.float64)

loaded_predictions = classify_scores(

    loaded_scores,

    loaded_threshold,

    loaded_tolerance
)


# ==========================================
# 15. Numerical Consistency Diagnostics
# ==========================================

score_differences = np.abs(
    fraud_scores - loaded_scores
)

max_score_difference = float(
    score_differences.max()
)

prediction_mismatches = int(

    np.count_nonzero(
        predictions != loaded_predictions
    )
)

print(
    "\nMaximum score difference:",
    f"{max_score_difference:.16e}"
)

print(
    "Prediction mismatches:",
    prediction_mismatches
)

print(
    "Allowed score tolerance:",
    SCORE_TOLERANCE
)

# Show diagnostic details if predictions differ.

if prediction_mismatches > 0:

    mismatch_indices = np.flatnonzero(

        predictions != loaded_predictions
    )

    diagnostics = pd.DataFrame({

        "Row_Index": mismatch_indices,

        "Original_Score":
            fraud_scores[mismatch_indices],

        "Reloaded_Score":
            loaded_scores[mismatch_indices],

        "Original_Prediction":
            predictions[mismatch_indices],

        "Reloaded_Prediction":
            loaded_predictions[mismatch_indices],

        "Actual_Class":
            y_val.to_numpy()[mismatch_indices]
    })

    diagnostics.to_csv(

        REPORTS_DIR /
        "prediction_mismatch_diagnostics.csv",

        index=False,

        float_format="%.17g"
    )

    print("\nPrediction mismatch details:")

    print(
        diagnostics.head(10).to_string(
            index=False,
            float_format=lambda x: f"{x:.17g}"
        )
    )

# Strict verification checks.

assert np.allclose(

    fraud_scores,

    loaded_scores,

    rtol=0,

    atol=SCORE_TOLERANCE

), "Reloaded model fraud scores are inconsistent."

assert np.array_equal(

    predictions,

    loaded_predictions

), "Reloaded model classifications are inconsistent."

print("\nSaved model bundle verification passed!")

print(
    "Predictions are consistent after reloading."
)


# ==========================================
# 16. Verify Reloaded Scaler
# ==========================================

loaded_scaler = loaded_bundle["scaler"]

assert np.array_equal(

    scaler.center_,

    loaded_scaler.center_
)

assert np.array_equal(

    scaler.scale_,

    loaded_scaler.scale_
)

assert loaded_scaler.n_features_in_ == len(
    scaled_columns
)

print("Saved scaler verification passed!")


# ==========================================
# 17. Save Verified Deployment Artifacts
# ==========================================

# Replace previous bundle only after checks pass.

temporary_bundle_path.replace(
    bundle_path
)

print("\nVerified deployment model bundle saved!")

joblib.dump(

    model,

    MODELS_DIR / "final_model.joblib",

    compress=3
)

print("Standalone final model saved!")

with open(

    MODELS_DIR / "final_model_config.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        configuration,

        file,

        indent=4
    )

print("Final model configuration saved!")


# ==========================================
# 18. Save Final Validation Predictions
# ==========================================

predictions_df = pd.DataFrame({

    "Actual_Class": y_val.to_numpy(),

    "Predicted_Class": predictions,

    "Fraud_Score": fraud_scores
})

predictions_df["Correct_Prediction"] = (

    predictions_df["Actual_Class"] ==

    predictions_df["Predicted_Class"]
)

predictions_df["Prediction_Label"] = (

    predictions_df["Predicted_Class"].map({

        0: "Legitimate",

        1: "Fraud"
    })
)

predictions_df.to_csv(

    REPORTS_DIR /
    "final_validation_predictions.csv",

    index=False,

    float_format="%.17g"
)

print("\nFinal validation predictions saved!")


# ==========================================
# 19. Save Final Model Metrics
# ==========================================

metrics_df = pd.DataFrame([{

    "Model": model_name,

    "Model Version": MODEL_VERSION,

    "Strategy": SELECTED_STRATEGY,

    "Threshold": threshold,

    "Score Tolerance": SCORE_TOLERANCE,

    **metrics
}])

metrics_df.to_csv(

    REPORTS_DIR /
    "final_validation_metrics.csv",

    index=False,

    float_format="%.17g"
)

print("Final validation metrics saved!")


# ==========================================
# 20. Save Verification Report
# ==========================================

verification_report = {

    "model_name": model_name,

    "model_version": MODEL_VERSION,

    "decision_threshold": threshold,

    "score_tolerance": SCORE_TOLERANCE,

    "maximum_score_difference":
        max_score_difference,

    "prediction_mismatches":
        prediction_mismatches,

    "validation_samples": len(y_val),

    "single_threaded_prediction": (
        model.get_params().get("n_jobs") == 1
    ),

    "model_compatibility_verified": True,

    "previous_metrics_verified": True,

    "prediction_repeatability_verified": True,

    "bundle_reload_verified": True,

    "scaler_verified": True,

    "test_evaluated": False,

    "verification_status": "PASSED"
}

with open(

    REPORTS_DIR /
    "model_bundle_verification.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        verification_report,

        file,

        indent=4
    )

print("Model bundle verification report saved!")


# ==========================================
# 21. Save Final Model Selection Report
# ==========================================

summary = f"""
FRAUDLENS-AI
FINAL MODEL SELECTION REPORT
==================================================

Model Version: {MODEL_VERSION}

Selected Model: {model_name}

Selection Strategy: {SELECTED_STRATEGY}

Decision Threshold: {threshold}

Score Tolerance: {SCORE_TOLERANCE}

Effective Threshold: {threshold - SCORE_TOLERANCE}

Input Features: {len(feature_names)}

Scaled Features: {scaled_columns}

Prediction Threads: {model.get_params().get("n_jobs")}

SELECTION RATIONALE
--------------------------------------------------

The selected model achieves the experimental
minimum validation recall target of 80 percent
while minimizing false positive alerts among
the evaluated candidates.

FINAL VALIDATION METRICS
--------------------------------------------------

{json.dumps(metrics, indent=4)}

CLASSIFICATION REPORT
--------------------------------------------------

{report}

CONFUSION MATRIX
--------------------------------------------------

{cm}

NUMERICAL STABILITY
--------------------------------------------------

Single-threaded prediction is used.

A numerical tolerance of {SCORE_TOLERANCE}
is applied consistently during classification.

The original validation metrics were verified
after applying the numerical tolerance.

MODEL BUNDLE VERIFICATION
--------------------------------------------------

Maximum Score Difference:
{max_score_difference:.16e}

Prediction Mismatches:
{prediction_mismatches}

Prediction Repeatability: PASSED

Model Reload Verification: PASSED

Scaler Verification: PASSED

Overall Verification Status: PASSED

MODEL ARTIFACTS
--------------------------------------------------

final_model.joblib
final_model_config.json
fraudlens_model_bundle.joblib

LIMITATIONS
--------------------------------------------------

Model selection was performed on validation data.

Validation metrics may be optimistic.

Model scores are not assumed to be calibrated
fraud probabilities.

The recall target is experimental.

The numerical tolerance slightly changes
the effective decision boundary.

Raw-input inference testing remains pending.

The model has not been evaluated on the
unseen test dataset.

Production readiness has not been established.

==================================================
"""

(REPORTS_DIR / "final_model_selection.txt").write_text(

    summary,

    encoding="utf-8"
)

print("Final model selection report saved!")


# ==========================================
# 22. Final Output
# ==========================================

print("\n" + "=" * 60)

print("FINAL MODEL SELECTION COMPLETED!")

print("=" * 60)

print("\nSelected model:", model_name)

print("Model version:", MODEL_VERSION)

print("Decision threshold:", repr(threshold))

print("Score tolerance:", SCORE_TOLERANCE)

print("\nFinal Validation Performance:")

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
    "Fraud detected:",
    metrics["true_positives"]
)

print(
    "Fraud missed:",
    metrics["false_negatives"]
)

print(
    "False alerts:",
    metrics["false_positives"]
)

print("\nDeployment artifacts:")

print("1. final_model.joblib")

print("2. final_model_config.json")

print("3. fraudlens_model_bundle.joblib")

print("\nVerification:")

print(
    "Maximum score difference:",
    f"{max_score_difference:.16e}"
)

print(
    "Prediction mismatches:",
    prediction_mismatches
)

print("Bundle verification: PASSED")

print("\nBundle size:")

print(
    f"{bundle_path.stat().st_size / (1024 ** 2):.2f} MB"
)

print("\nModels saved in:")

print(MODELS_DIR)

print("\nReports saved in:")

print(REPORTS_DIR)

print("\nAll validation checks passed.")

print("Test dataset remains untouched.")

print("\nNext Phase: Final Unseen Test Evaluation")
