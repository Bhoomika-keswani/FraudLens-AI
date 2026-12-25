"""Shared cloud-demo helpers. Local mode retains the original detailed checks."""
import os
import math

import numpy as np

IDENTITY = ("model_bundle_sha256", "model_name", "model_version",
            "decision_threshold", "effective_threshold", "score_tolerance")
SCORES = ("accuracy", "precision", "recall", "f1_score", "f2_score",
          "roc_auc", "average_precision", "specificity", "balanced_accuracy",
          "false_positive_rate", "false_negative_rate", "alert_rate")
COUNTS = ("true_negatives", "false_positives", "false_negatives",
          "true_positives", "test_samples")


def cloud_mode():
    return os.getenv("FRAUDLENS_CLOUD_MODE", "0").strip() == "1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b, tol=1e-8):
    return math.isclose(float(a), float(b), rel_tol=1e-7, abs_tol=tol)


def ratio(a, b):
    return a / b if b else 0.0


def verify_public_evaluation(report):
    require(report["test_evaluated"] is True, "Missing official evaluation")
    m = report["test_metrics"]
    for key in COUNTS:
        require(type(m[key]) is int and m[key] >= 0, "Invalid count: " + key)
    tn, fp, fn, tp, n = (m[k] for k in COUNTS)
    require(n > 0 and tn + fp + fn + tp == n, "Invalid sample count")
    for key in SCORES:
        require(math.isfinite(m[key]) and 0 <= m[key] <= 1, "Invalid metric: " + key)
    p, r, s = ratio(tp, tp + fp), ratio(tp, tp + fn), ratio(tn, tn + fp)
    expected = {
        "accuracy": ratio(tn + tp, n), "precision": p, "recall": r,
        "f1_score": ratio(2*p*r, p+r), "f2_score": ratio(5*p*r, 4*p+r),
        "specificity": s, "balanced_accuracy": (r+s)/2,
        "false_positive_rate": ratio(fp, tn+fp), "false_negative_rate": ratio(fn, tp+fn),
        "alert_rate": ratio(tp+fp, n),
    }
    for key, value in expected.items():
        require(close(m[key], value), "Aggregate metric mismatch: " + key)
    a = report["public_amount_analysis"]
    total, detected, missed, false_alert, rate = (
        a[k] for k in ("total_fraud_amount", "detected_fraud_amount",
                       "missed_fraud_amount", "false_alert_amount",
                       "fraud_amount_detection_rate"))
    require(all(math.isfinite(v) and v >= 0 for v in (total, detected, missed, false_alert, rate)),
            "Invalid aggregate amount")
    require(close(total, detected + missed, 0.02), "Aggregate amounts mismatch")
    require(0 <= rate <= 1 and close(rate, ratio(detected, total), 0.00001),
            "Aggregate amount rate mismatch")
    return True


def verify_public_curves(data, metrics, report):
    verify_public_evaluation(report)
    require(data["format_version"] == 1, "Unknown public curve format")
    for k in IDENTITY:
        require(data[k] == report[k], "Curve/report identity mismatch: " + k)
    for k in COUNTS + SCORES:
        require(close(data["test_metrics"][k], metrics[k]) and
                close(report["test_metrics"][k], metrics[k]), "Curve metric mismatch: " + k)
    require(close(data["prevalence"], ratio(metrics["true_positives"] + metrics["false_negatives"],
                                           metrics["test_samples"])), "Incorrect prevalence")
    for name, xkey, ykey in (("roc", "fpr", "tpr"), ("pr", "recall", "precision")):
        x, y = np.asarray(data[name][xkey], dtype=float), np.asarray(data[name][ykey], dtype=float)
        require(x.ndim == y.ndim == 1 and 2 <= len(x) == len(y) <= 1000,
                "Invalid curve size")
        require(np.isfinite(x).all() and np.isfinite(y).all() and
                ((0 <= x) & (x <= 1)).all() and ((0 <= y) & (y <= 1)).all(),
                "Invalid curve coordinates")
        if name == "roc":
            require(np.all(np.diff(x) >= 0) and np.all(np.diff(y) >= 0) and
                    close(x[0], 0) and close(y[0], 0) and close(x[-1], 1) and close(y[-1], 1),
                    "Invalid ROC curve")
        else:
            require(np.all(np.diff(x) <= 0) and close(x[0], 1) and close(x[-1], 0),
                    "Invalid PR curve")
    return True
