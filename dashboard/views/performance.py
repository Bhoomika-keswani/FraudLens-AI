
"""
FraudLens-AI
Model Performance Dashboard
"""

import json
from deployment_support import cloud_mode, verify_public_curves
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from sklearn.metrics import (
    roc_curve,
    precision_recall_curve,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

from dashboard.config import (
    REPORTS_DIR,
    COLORS,
    PLOTLY_TEMPLATE,
    MODEL_SCORE_NOTE,
)

from dashboard.api_client import (
    FraudLensAPIClient,
    APIClientError,
)

from dashboard.components import (
    render_page_header,
    render_section_header,
    render_kpi_grid,
    render_api_error,
    render_model_notice,
)

from dashboard.charts import (
    create_confusion_matrix_chart,
    create_model_performance_chart,
    get_chart_config,
)


# ============================================================
# CONFIGURATION
# ============================================================

METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1_score": "F1 Score",
    "f2_score": "F2 Score",
    "roc_auc": "ROC-AUC",
    "average_precision": "Average Precision",
}

EVALUATION_PATH = (
    REPORTS_DIR / ("public_evaluation.json" if cloud_mode() else "final_evaluation_results.json")
)

PREDICTIONS_PATH = (
    REPORTS_DIR / "final_test_predictions.csv"
)


# ============================================================
# DATA LOADING
# ============================================================

def fetch_performance_data():

    with FraudLensAPIClient() as client:

        metrics = client.get_model_metrics()

        model_info = client.get_model_info()

    validate_performance_metrics(metrics)

    return metrics, model_info


def load_evaluation_report():

    if not EVALUATION_PATH.is_file():

        raise FileNotFoundError(
            f"Evaluation report not found: {EVALUATION_PATH}"
        )

    with EVALUATION_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


def load_test_predictions():

    if cloud_mode():
        with (REPORTS_DIR / "public_performance_curves.json").open("r", encoding="utf-8") as file:
            return json.load(file)

    if not PREDICTIONS_PATH.is_file():

        raise FileNotFoundError(
            f"Predictions report not found: {PREDICTIONS_PATH}"
        )

    predictions = pd.read_csv(PREDICTIONS_PATH)

    required_columns = [
        "Actual_Class",
        "Predicted_Class",
        "Fraud_Score",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in predictions.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing prediction columns: {missing_columns}"
        )

    if predictions.empty:

        raise ValueError(
            "Test predictions are empty."
        )

    if predictions[required_columns].isna().any().any():

        raise ValueError(
            "Test predictions contain missing values."
        )

    return predictions


# ============================================================
# DATA VALIDATION
# ============================================================

def validate_performance_metrics(metrics):

    rate_fields = [
        *METRIC_LABELS.keys(),
        "specificity",
        "balanced_accuracy",
        "false_positive_rate",
        "false_negative_rate",
        "alert_rate",
        "decision_threshold",
    ]

    for field in rate_fields:

        value = metrics[field]

        if isinstance(value, bool):

            raise ValueError(
                f"Invalid metric: {field}"
            )

        if not math.isfinite(value):

            raise ValueError(
                f"Non-finite metric: {field}"
            )

        if not 0 <= value <= 1:

            raise ValueError(
                f"Metric outside valid range: {field}"
            )

    count_fields = [
        "true_negatives",
        "false_positives",
        "false_negatives",
        "true_positives",
        "test_samples",
    ]

    for field in count_fields:

        value = metrics[field]

        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
        ):

            raise ValueError(
                f"Invalid transaction count: {field}"
            )

    tn = metrics["true_negatives"]
    fp = metrics["false_positives"]
    fn = metrics["false_negatives"]
    tp = metrics["true_positives"]

    total = tn + fp + fn + tp

    if total <= 0:

        raise ValueError(
            "Test dataset must not be empty."
        )

    if total != metrics["test_samples"]:

        raise ValueError(
            "Confusion matrix totals are inconsistent."
        )

    precision = tp / (tp + fp) if tp + fp else 0.0

    recall = tp / (tp + fn) if tp + fn else 0.0

    specificity = tn / (tn + fp) if tn + fp else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    f2 = (
        5 * precision * recall / (4 * precision + recall)
        if 4 * precision + recall
        else 0.0
    )

    expected_metrics = {
        "accuracy": (tn + tp) / total,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1_score": f1,
        "f2_score": f2,
        "balanced_accuracy": (recall + specificity) / 2,
        "false_positive_rate": (
            fp / (tn + fp) if tn + fp else 0.0
        ),
        "false_negative_rate": (
            fn / (tp + fn) if tp + fn else 0.0
        ),
        "alert_rate": (tp + fp) / total,
    }

    for field, expected in expected_metrics.items():

        if not math.isclose(
            metrics[field],
            expected,
            rel_tol=1e-7,
            abs_tol=1e-9,
        ):

            raise ValueError(
                f"Inconsistent performance metric: {field}"
            )

    return True


def validate_evaluation_artifacts(
    metrics,
    model_info,
    report,
    predictions,
):

    if report["model_bundle_sha256"] != (
        model_info["model_bundle_sha256"]
    ):

        raise ValueError(
            "Evaluation report model hash does not match."
        )

    if report["test_evaluated"] is not True:

        raise ValueError(
            "Official test evaluation is unavailable."
        )

    for field in ["model_name", "model_version"]:

        if not (
            metrics[field]
            == model_info[field]
            == report[field]
        ):

            raise ValueError(
                f"Model identity mismatch: {field}"
            )

    if not math.isclose(
        metrics["decision_threshold"],
        report["decision_threshold"],
        rel_tol=0,
        abs_tol=1e-12,
    ):

        raise ValueError(
            "Evaluation threshold mismatch."
        )

    if not math.isclose(
        metrics["decision_threshold"],
        model_info["decision_threshold"],
        rel_tol=0,
        abs_tol=1e-12,
    ):

        raise ValueError(
            "Model threshold mismatch."
        )

    for field in METRIC_LABELS:

        if not math.isclose(
            metrics[field],
            report["test_metrics"][field],
            rel_tol=1e-7,
            abs_tol=1e-9,
        ):

            raise ValueError(
                f"Evaluation report mismatch: {field}"
            )

    if isinstance(predictions, dict):
        return verify_public_curves(predictions, metrics, report)

    if len(predictions) != metrics["test_samples"]:

        raise ValueError(
            "Prediction count mismatch."
        )

    actual = predictions["Actual_Class"].to_numpy()

    predicted = predictions["Predicted_Class"].to_numpy()

    scores = predictions["Fraud_Score"].to_numpy(
        dtype=float
    )

    if not np.isin(actual, [0, 1]).all():

        raise ValueError(
            "Invalid actual class labels."
        )

    if not np.isin(predicted, [0, 1]).all():

        raise ValueError(
            "Invalid predicted class labels."
        )

    if not np.isfinite(scores).all():

        raise ValueError(
            "Non-finite fraud scores."
        )

    if ((scores < 0) | (scores > 1)).any():

        raise ValueError(
            "Fraud scores outside valid range."
        )

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1],
    ).ravel()

    expected_counts = [
        metrics["true_negatives"],
        metrics["false_positives"],
        metrics["false_negatives"],
        metrics["true_positives"],
    ]

    if [tn, fp, fn, tp] != expected_counts:

        raise ValueError(
            "Saved predictions do not match official counts."
        )

    if not math.isclose(
        roc_auc_score(actual, scores),
        metrics["roc_auc"],
        rel_tol=1e-7,
        abs_tol=1e-9,
    ):

        raise ValueError(
            "ROC-AUC verification failed."
        )

    if not math.isclose(
        average_precision_score(actual, scores),
        metrics["average_precision"],
        rel_tol=1e-7,
        abs_tol=1e-9,
    ):

        raise ValueError(
            "Average Precision verification failed."
        )

    return True


# ============================================================
# FORMATTING
# ============================================================

def format_percentage(value, decimals=2):

    return f"{value * 100:.{decimals}f}%"


def create_kpi(
    label,
    value,
    description="",
    color="primary",
):

    return {
        "label": label,
        "value": value,
        "description": description,
        "color": color,
    }


# ============================================================
# INTERACTIVE CHARTS
# ============================================================

def apply_chart_layout(
    figure,
    title,
    x_title,
    y_title,
):

    figure.update_layout(
        template=PLOTLY_TEMPLATE,
        title=title,
        height=460,
        paper_bgcolor=COLORS["background"],
        plot_bgcolor=COLORS["secondary_background"],
        font=dict(
            color=COLORS["text"],
            size=13,
        ),
        xaxis_title=x_title,
        yaxis_title=y_title,
        margin=dict(
            l=60,
            r=30,
            t=70,
            b=60,
        ),
        hovermode="closest",
        legend=dict(
            orientation="h",
            y=-0.22,
        ),
    )

    return figure


def create_roc_chart(predictions, metrics):

    if isinstance(predictions, dict):
        fpr, tpr = predictions["roc"]["fpr"], predictions["roc"]["tpr"]
    else:
        actual = predictions["Actual_Class"]
        scores = predictions["Fraud_Score"]
        fpr, tpr, _ = roc_curve(actual, scores)

    figure = go.Figure()

    figure.add_trace(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            name=f"ROC-AUC: {metrics['roc_auc']:.4f}",
            line=dict(
                color=COLORS["primary"],
                width=3,
            ),
            hovertemplate=(
                "False Positive Rate: %{x:.4f}"
                "<br>True Positive Rate: %{y:.4f}"
                "<extra></extra>"
            ),
        )
    )

    figure.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random baseline",
            line=dict(
                color=COLORS["muted_text"],
                dash="dash",
            ),
        )
    )

    figure.add_trace(
        go.Scatter(
            x=[metrics["false_positive_rate"]],
            y=[metrics["recall"]],
            mode="markers",
            name="Selected operating point",
            marker=dict(
                color=COLORS["warning"],
                size=12,
            ),
        )
    )

    apply_chart_layout(
        figure,
        "Receiver Operating Characteristic",
        "False Positive Rate",
        "True Positive Rate",
    )

    figure.update_xaxes(range=[0, 1])

    figure.update_yaxes(range=[0, 1.03])

    return figure


def create_pr_chart(predictions, metrics):

    if isinstance(predictions, dict):
        precision, recall = predictions["pr"]["precision"], predictions["pr"]["recall"]
        prevalence = predictions["prevalence"]
    else:
        actual = predictions["Actual_Class"]
        scores = predictions["Fraud_Score"]
        precision, recall, _ = precision_recall_curve(actual, scores)
        prevalence = float(actual.mean())

    figure = go.Figure()

    figure.add_trace(
        go.Scatter(
            x=recall,
            y=precision,
            mode="lines",
            name=(
                f"AP: {metrics['average_precision']:.4f}"
            ),
            line=dict(
                color=COLORS["success"],
                width=3,
            ),
            hovertemplate=(
                "Recall: %{x:.4f}"
                "<br>Precision: %{y:.4f}"
                "<extra></extra>"
            ),
        )
    )

    figure.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[prevalence, prevalence],
            mode="lines",
            name=f"Baseline: {prevalence:.4f}",
            line=dict(
                color=COLORS["muted_text"],
                dash="dash",
            ),
        )
    )

    figure.add_trace(
        go.Scatter(
            x=[metrics["recall"]],
            y=[metrics["precision"]],
            mode="markers",
            name="Selected operating point",
            marker=dict(
                color=COLORS["warning"],
                size=12,
            ),
        )
    )

    apply_chart_layout(
        figure,
        "Precision-Recall Curve",
        "Recall",
        "Precision",
    )

    figure.update_xaxes(range=[0, 1])

    figure.update_yaxes(range=[0, 1.03])

    return figure


def create_validation_comparison(report):

    validation = report["validation_metrics"]

    test = report["test_metrics"]

    rows = []

    for field, label in METRIC_LABELS.items():

        rows.append({
            "Metric": label,
            "Validation": validation[field] * 100,
            "Test": test[field] * 100,
            "Difference (pp)": (
                test[field] - validation[field]
            ) * 100,
        })

    return pd.DataFrame(rows)


def create_comparison_chart(comparison):

    figure = go.Figure()

    figure.add_trace(
        go.Bar(
            x=comparison["Metric"],
            y=comparison["Validation"],
            name="Validation",
            marker_color=COLORS["secondary"],
            hovertemplate="%{y:.2f}%<extra></extra>",
        )
    )

    figure.add_trace(
        go.Bar(
            x=comparison["Metric"],
            y=comparison["Test"],
            name="Held-out Test",
            marker_color=COLORS["primary"],
            hovertemplate="%{y:.2f}%<extra></extra>",
        )
    )

    apply_chart_layout(
        figure,
        "Validation vs Test Performance",
        "Evaluation Metric",
        "Score (%)",
    )

    figure.update_layout(barmode="group")

    figure.update_yaxes(range=[0, 105])

    return figure


# ============================================================
# PERFORMANCE KPI CARDS
# ============================================================

def render_performance_kpis(metrics):

    render_section_header(
        "Core Performance Metrics",
        "Official results from the held-out test dataset.",
    )

    cards = [
        create_kpi(
            "Accuracy",
            format_percentage(metrics["accuracy"], 4),
            "Overall correct predictions",
        ),
        create_kpi(
            "Precision",
            format_percentage(metrics["precision"]),
            "Correct fraud alerts",
            "success",
        ),
        create_kpi(
            "Recall",
            format_percentage(metrics["recall"]),
            "Actual fraud cases detected",
            "warning",
        ),
        create_kpi(
            "F1 Score",
            format_percentage(metrics["f1_score"]),
            "Precision-recall balance",
        ),
    ]

    render_kpi_grid(cards, columns=4)

    cards = [
        create_kpi(
            "F2 Score",
            format_percentage(metrics["f2_score"]),
            "Recall-weighted performance",
        ),
        create_kpi(
            "ROC-AUC",
            format_percentage(metrics["roc_auc"]),
            "Ranking discrimination",
        ),
        create_kpi(
            "Average Precision",
            format_percentage(
                metrics["average_precision"]
            ),
            "Precision-recall ranking quality",
        ),
    ]

    render_kpi_grid(cards, columns=3)

    st.info(
        "Accuracy alone is insufficient for fraud detection "
        "because legitimate transactions greatly outnumber "
        "fraudulent transactions."
    )


# ============================================================
# CONFUSION MATRIX
# ============================================================

def render_confusion_analysis(metrics):

    render_section_header(
        "Confusion Matrix Analysis",
        "Actual classes compared with model predictions.",
    )

    figure = create_confusion_matrix_chart(metrics)

    st.plotly_chart(
        figure,
        width="stretch",
        config=get_chart_config(),
        key="performance_confusion_matrix",
    )

    cards = [
        create_kpi(
            "True Negatives",
            f"{metrics['true_negatives']:,}",
            "Correct legitimate predictions",
            "primary",
        ),
        create_kpi(
            "True Positives",
            f"{metrics['true_positives']:,}",
            "Correct fraud detections",
            "success",
        ),
        create_kpi(
            "False Positives",
            f"{metrics['false_positives']:,}",
            "Legitimate transactions flagged",
            "warning",
        ),
        create_kpi(
            "False Negatives",
            f"{metrics['false_negatives']:,}",
            "Fraud transactions missed",
            "danger",
        ),
    ]

    render_kpi_grid(cards, columns=4)


# ============================================================
# ERROR RATES
# ============================================================

def render_error_rates(metrics):

    render_section_header(
        "Error Rates & Reliability",
        "Additional indicators of classification behavior.",
    )

    cards = [
        create_kpi(
            "Specificity",
            format_percentage(metrics["specificity"], 4),
            "Legitimate cases correctly identified",
            "success",
        ),
        create_kpi(
            "Balanced Accuracy",
            format_percentage(
                metrics["balanced_accuracy"]
            ),
            "Mean of recall and specificity",
        ),
        create_kpi(
            "False Positive Rate",
            format_percentage(
                metrics["false_positive_rate"], 4
            ),
            "Legitimate cases incorrectly flagged",
            "warning",
        ),
        create_kpi(
            "False Negative Rate",
            format_percentage(
                metrics["false_negative_rate"]
            ),
            "Actual fraud cases missed",
            "danger",
        ),
    ]

    render_kpi_grid(cards, columns=4)

    st.metric(
        "Overall Alert Rate",
        format_percentage(metrics["alert_rate"], 4),
    )


# ============================================================
# PERFORMANCE VISUALIZATION
# ============================================================

def render_performance_charts(metrics, predictions):

    if isinstance(predictions, dict):
        st.caption("Cloud demo: curves use sampled aggregate plot points; displayed official metrics and operating point remain exact. Individual test predictions are not distributed.")

    render_section_header(
        "Model Performance Visualization",
        "Interactive evaluation charts.",
    )

    st.plotly_chart(
        create_model_performance_chart(metrics),
        width="stretch",
        config=get_chart_config(),
        key="performance_metric_chart",
    )

    st.divider()

    render_section_header(
        "ROC Curve",
        "Ranking performance across classification thresholds.",
    )

    st.plotly_chart(
        create_roc_chart(predictions, metrics),
        width="stretch",
        config=get_chart_config(),
        key="performance_roc_curve",
    )

    st.caption(
        "The yellow marker represents the selected model's "
        "operating point."
    )

    st.divider()

    render_section_header(
        "Precision-Recall Curve",
        "Fraud detection performance under class imbalance.",
    )

    st.plotly_chart(
        create_pr_chart(predictions, metrics),
        width="stretch",
        config=get_chart_config(),
        key="performance_pr_curve",
    )

    st.info(
        "Precision-Recall analysis is particularly useful "
        "when the positive class is rare."
    )


# ============================================================
# VALIDATION VS TEST
# ============================================================

def render_validation_comparison(report):

    render_section_header(
        "Validation vs Test Comparison",
        "Performance before and after held-out evaluation.",
    )

    comparison = create_validation_comparison(report)

    st.plotly_chart(
        create_comparison_chart(comparison),
        width="stretch",
        config=get_chart_config(),
        key="performance_validation_comparison",
    )

    display = comparison.copy()

    for column in ["Validation", "Test"]:

        display[column] = display[column].map(
            lambda value: f"{value:.2f}%"
        )

    display["Difference (pp)"] = (
        display["Difference (pp)"].map(
            lambda value: f"{value:+.2f}"
        )
    )

    st.dataframe(
        display,
        width="stretch",
        hide_index=True,
    )

    st.caption(
        "Difference = Test minus Validation, expressed "
        "in percentage points."
    )

    st.warning(
        "Validation results were used during model selection. "
        "Held-out test results provide a separate evaluation "
        "and are the primary reported performance metrics."
    )


# ============================================================
# MODEL INSIGHTS
# ============================================================

def render_performance_insights(
    metrics,
    model_info,
    report,
):

    render_section_header(
        "Performance Insights",
        "Interpretation of the official evaluation results.",
    )

    tp = metrics["true_positives"]

    fn = metrics["false_negatives"]

    fp = metrics["false_positives"]

    total_fraud = tp + fn

    st.success(
        f"The model correctly detected {tp} of "
        f"{total_fraud} fraudulent transactions."
    )

    st.warning(
        f"The model missed {fn} fraudulent transactions "
        f"and incorrectly flagged {fp} legitimate transactions."
    )

    validation_recall = report[
        "validation_metrics"
    ]["recall"]

    test_recall = metrics["recall"]

    st.info(
        f"Validation recall was "
        f"{format_percentage(validation_recall)}, "
        f"while held-out test recall was "
        f"{format_percentage(test_recall)}."
    )

    if (
        model_info["selection_strategy"]
        == "Minimum 80% Recall"
    ):

        target = 0.80

        if test_recall < target:

            difference = (target - test_recall) * 100

            st.warning(
                "The 80% validation recall target was not "
                "maintained on the held-out test dataset. "
                f"Test recall was {difference:.2f} "
                "percentage points below the target."
            )

        else:

            st.success(
                "Held-out test recall met the 80% target."
            )

    st.caption(
        "The decision threshold remains fixed. "
        "No test-set threshold optimization is performed."
    )


# ============================================================
# LIMITATIONS
# ============================================================

def render_evaluation_limitations(metrics):

    render_section_header(
        "Evaluation Limitations",
        "Responsible interpretation of model performance.",
    )

    fraud_count = (
        metrics["true_positives"]
        + metrics["false_negatives"]
    )

    st.markdown(
        f"""
- The held-out test dataset contains only
  **{fraud_count} actual fraud cases**.
- Results are based on historical transactions.
- Random stratified evaluation does not establish
  future chronological performance.
- Fraud scores are not calibrated probabilities.
- Changing fraud patterns may reduce future performance.
- Real-world operational costs and recovered funds
  are unavailable.
- Production deployment requires additional security,
  monitoring and external validation.
"""
    )

    st.caption(MODEL_SCORE_NOTE)


# ============================================================
# MODEL CONFIGURATION
# ============================================================

def render_performance_model_details(
    metrics,
    model_info,
    report,
):

    with st.expander("View Evaluation & Model Details"):

        st.write(
            "**Model:**",
            model_info["model_name"],
        )

        st.write(
            "**Version:**",
            model_info["model_version"],
        )

        st.write(
            "**Selection strategy:**",
            model_info["selection_strategy"],
        )

        st.write(
            "**Evaluation dataset:**",
            metrics["evaluation_dataset"],
        )

        st.write(
            "**Test samples:**",
            f"{metrics['test_samples']:,}",
        )

        st.write("**Decision threshold:**")

        st.code(
            str(model_info["decision_threshold"]),
            language="text",
        )

        st.write("**Effective threshold:**")

        st.code(
            str(model_info["effective_threshold"]),
            language="text",
        )

        st.write("**Model bundle SHA-256:**")

        st.code(
            model_info["model_bundle_sha256"],
            language="text",
        )

        st.write("**Official test metrics:**")

        st.json(metrics)

        st.write("**Evaluation confidence intervals:**")

        st.json(
            report.get("confidence_intervals", {})
        )

        st.write("**Evaluation integrity:**")

        st.json({
            "model_retrained": report.get(
                "model_retrained"
            ),
            "threshold_changed": report.get(
                "threshold_changed"
            ),
            "model_artifact_modified": report.get(
                "model_artifact_modified"
            ),
            "test_evaluated": report.get(
                "test_evaluated"
            ),
        })


# ============================================================
# MAIN PAGE
# ============================================================

def render_performance():

    render_page_header(
        "Model Performance",
        "Evaluate model reliability, classification "
        "performance and generalization.",
        "📊",
    )

    st.info(
        "All reported performance metrics are based on "
        "the official historical held-out test dataset."
    )

    try:

        metrics, model_info = fetch_performance_data()

        report = load_evaluation_report()

        predictions = load_test_predictions()

        validate_evaluation_artifacts(
            metrics,
            model_info,
            report,
            predictions,
        )

    except APIClientError as error:

        render_api_error(error)

        return

    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
    ) as error:

        st.error(
            f"Unable to load performance data: {error}"
        )

        return

    render_performance_kpis(metrics)

    st.divider()

    render_confusion_analysis(metrics)

    st.divider()

    render_error_rates(metrics)

    st.divider()

    render_performance_charts(
        metrics,
        predictions,
    )

    st.divider()

    render_validation_comparison(report)

    st.divider()

    render_performance_insights(
        metrics,
        model_info,
        report,
    )

    st.divider()

    render_evaluation_limitations(metrics)

    render_performance_model_details(
        metrics,
        model_info,
        report,
    )

    st.divider()

    render_model_notice()


# ============================================================
# AUTOMATED TESTS
# ============================================================

def run_performance_tests():

    print("=" * 60)

    print("FRAUDLENS-AI MODEL PERFORMANCE TESTS")

    print("=" * 60)

    passed = 0

    metrics, model_info = fetch_performance_data()

    print("[PASS] API performance data loaded")

    passed += 1

    assert validate_performance_metrics(metrics)

    print("[PASS] Performance metrics validated")

    passed += 1

    report = load_evaluation_report()

    predictions = load_test_predictions()

    print("[PASS] Evaluation artifacts loaded")

    passed += 1

    assert validate_evaluation_artifacts(
        metrics,
        model_info,
        report,
        predictions,
    )

    print("[PASS] Evaluation integrity verified")

    passed += 1

    assert format_percentage(0.75) == "75.00%"

    print("[PASS] Percentage formatting verified")

    passed += 1

    roc_figure = create_roc_chart(
        predictions,
        metrics,
    )

    assert len(roc_figure.data) == 3

    roc_figure.to_json()

    print("[PASS] ROC curve generated")

    passed += 1

    pr_figure = create_pr_chart(
        predictions,
        metrics,
    )

    assert len(pr_figure.data) == 3

    pr_figure.to_json()

    print("[PASS] Precision-Recall curve generated")

    passed += 1

    comparison = create_validation_comparison(
        report
    )

    assert len(comparison) == len(METRIC_LABELS)

    assert not comparison.isna().any().any()

    print("[PASS] Validation comparison generated")

    passed += 1

    comparison_figure = create_comparison_chart(
        comparison
    )

    assert len(comparison_figure.data) == 2

    comparison_figure.to_json()

    print("[PASS] Comparison chart generated")

    passed += 1

    create_confusion_matrix_chart(metrics).to_json()

    create_model_performance_chart(metrics).to_json()

    print("[PASS] Shared charts verified")

    passed += 1

    invalid_metrics = metrics.copy()

    invalid_metrics["recall"] = 2.0

    try:

        validate_performance_metrics(invalid_metrics)

    except ValueError:

        print("[PASS] Invalid metric rejected")

        passed += 1

    else:

        raise AssertionError(
            "Invalid metric was accepted."
        )

    print("=" * 60)

    print(f"Tests passed: {passed}/11")

    print(
        "Accuracy:",
        format_percentage(metrics["accuracy"], 4),
    )

    print(
        "Precision:",
        format_percentage(metrics["precision"]),
    )

    print(
        "Recall:",
        format_percentage(metrics["recall"]),
    )

    print(
        "F1 Score:",
        format_percentage(metrics["f1_score"]),
    )

    print(
        "ROC-AUC:",
        format_percentage(metrics["roc_auc"]),
    )

    print(
        "Average Precision:",
        format_percentage(
            metrics["average_precision"]
        ),
    )

    print(
        "Test transactions:",
        f"{metrics['test_samples']:,}",
    )

    print("MODEL PERFORMANCE PAGE: READY")

    print("=" * 60)


if __name__ == "__main__":

    run_performance_tests()
