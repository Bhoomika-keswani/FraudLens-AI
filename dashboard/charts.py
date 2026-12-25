"""
FraudLens-AI
Interactive Dashboard Charts

Reusable Plotly visualizations for fraud detection,
financial analytics, model evaluation and Explainable AI.
"""

from copy import deepcopy
import math

import plotly.graph_objects as go

from dashboard.config import (
    COLORS,
    PLOTLY_TEMPLATE,
    CHART_HEIGHT,
    LARGE_CHART_HEIGHT,
)


# ============================================================
# 1. COMMON CHART STYLING
# ============================================================

def apply_chart_style(fig, title, height=CHART_HEIGHT):
    """Apply consistent dashboard styling."""

    fig.update_layout(
        title=dict(
            text=title,
            x=0.02,
            font=dict(size=20),
        ),
        template=PLOTLY_TEMPLATE,
        height=height,
        paper_bgcolor=COLORS["background"],
        plot_bgcolor=COLORS["secondary_background"],
        font=dict(
            family="Arial, sans-serif",
            color=COLORS["text"],
            size=13,
        ),
        margin=dict(l=65, r=35, t=75, b=65),
        hoverlabel=dict(
            bgcolor=COLORS["card_background"],
            font_color=COLORS["text"],
        ),
        legend=dict(
            orientation="h",
            y=-0.18,
            x=0,
        ),
    )

    fig.update_xaxes(
        gridcolor=COLORS["border"],
        automargin=True,
    )

    fig.update_yaxes(
        gridcolor=COLORS["border"],
        automargin=True,
    )

    return fig


def validate_number(value, name, minimum=0, maximum=None):
    """Validate numeric chart inputs."""

    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric.")

    value = float(value)

    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")

    if value < minimum:
        raise ValueError(f"{name} is below minimum.")

    if maximum is not None and value > maximum:
        raise ValueError(f"{name} exceeds maximum.")

    return value


def validate_count(value, name):
    """Validate transaction counts."""

    value = validate_number(value, name)

    if not value.is_integer():
        raise ValueError(f"{name} must be an integer.")

    return int(value)


def create_empty_chart(title, message):
    """Create a safe empty-state figure."""

    fig = go.Figure()

    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(
            size=16,
            color=COLORS["muted_text"],
        ),
    )

    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)

    return apply_chart_style(fig, title)


# ============================================================
# 2. FRAUD DISTRIBUTION DONUT CHART
# ============================================================

def create_fraud_distribution_chart(
    legitimate_count,
    fraud_count,
):
    """Visualize legitimate and fraudulent transactions."""

    legitimate_count = validate_count(
        legitimate_count,
        "Legitimate count",
    )

    fraud_count = validate_count(
        fraud_count,
        "Fraud count",
    )

    total = legitimate_count + fraud_count

    if total == 0:
        return create_empty_chart(
            "Transaction Distribution",
            "No transactions available.",
        )

    fig = go.Figure(
        go.Pie(
            labels=["Legitimate", "Fraud"],
            values=[legitimate_count, fraud_count],
            hole=0.68,
            sort=False,
            marker=dict(
                colors=[
                    COLORS["legitimate"],
                    COLORS["fraud"],
                ],
                line=dict(
                    color=COLORS["background"],
                    width=2,
                ),
            ),
            textinfo="percent",
            hovertemplate=(
                "%{label}<br>"
                "Transactions: %{value:,}<br>"
                "Share: %{percent}"
                "<extra></extra>"
            ),
        )
    )

    fig.add_annotation(
        text=f"<b>{total:,}</b><br>Total Transactions",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=17),
    )

    return apply_chart_style(
        fig,
        "Transaction Distribution",
    )


# ============================================================
# 3. CONFUSION MATRIX
# ============================================================

def create_confusion_matrix_chart(metrics):
    """Visualize actual versus predicted classes."""

    tn = validate_count(
        metrics["true_negatives"], "True negatives"
    )

    fp = validate_count(
        metrics["false_positives"], "False positives"
    )

    fn = validate_count(
        metrics["false_negatives"], "False negatives"
    )

    tp = validate_count(
        metrics["true_positives"], "True positives"
    )

    matrix = [
        [tn, fp],
        [fn, tp],
    ]

    # Categorical colors keep rare errors visible,
    # even when legitimate transactions dominate.
    color_matrix = [
        [0, 1],
        [2, 3],
    ]

    labels = [
        [
            f"True Negative<br>{tn:,}",
            f"False Positive<br>{fp:,}",
        ],
        [
            f"False Negative<br>{fn:,}",
            f"True Positive<br>{tp:,}",
        ],
    ]

    fig = go.Figure(
        go.Heatmap(
            z=color_matrix,
            customdata=matrix,
            x=["Legitimate", "Fraud"],
            y=["Legitimate", "Fraud"],
            text=labels,
            texttemplate="%{text}",
            textfont=dict(
                size=14,
                color="#FFFFFF",
            ),
            colorscale=[
                [0.00, "#1D4ED8"],
                [0.25, "#1D4ED8"],
                [0.25, "#B45309"],
                [0.50, "#B45309"],
                [0.50, "#B91C1C"],
                [0.75, "#B91C1C"],
                [0.75, "#15803D"],
                [1.00, "#15803D"],
            ],
            zmin=-0.5,
            zmax=3.5,
            showscale=False,
            xgap=5,
            ygap=5,
            hovertemplate=(
                "Actual: %{y}<br>"
                "Predicted: %{x}<br>"
                "Transactions: %{customdata:,}"
                "<extra></extra>"
            ),
        )
    )

    fig.update_xaxes(title="Predicted Class")

    fig.update_yaxes(
        title="Actual Class",
        autorange="reversed",
    )

    return apply_chart_style(
        fig,
        "Confusion Matrix",
    )


# ============================================================
# 4. FRAUD DETECTION ANALYSIS
# ============================================================

def create_fraud_detection_chart(summary):
    """Compare detected and missed fraud transactions."""

    detected = validate_count(
        summary["detected_fraud_transactions"],
        "Detected fraud",
    )

    missed = validate_count(
        summary["missed_fraud_transactions"],
        "Missed fraud",
    )

    total = detected + missed

    if total == 0:
        return create_empty_chart(
            "Fraud Detection Analysis",
            "No actual fraud transactions available.",
        )

    fig = go.Figure(
        go.Bar(
            x=["Detected Fraud", "Missed Fraud"],
            y=[detected, missed],
            marker_color=[
                COLORS["success"],
                COLORS["danger"],
            ],
            text=[
                f"{detected:,}",
                f"{missed:,}",
            ],
            textposition="outside",
            cliponaxis=False,
            hovertemplate=(
                "%{x}<br>"
                "Transactions: %{y:,}"
                "<extra></extra>"
            ),
        )
    )

    fig.update_yaxes(
        title="Number of Transactions",
        range=[0, max(detected, missed) * 1.2],
    )

    fig.update_layout(showlegend=False)

    return apply_chart_style(
        fig,
        "Fraud Detection Analysis",
    )


# ============================================================
# 5. FINANCIAL IMPACT CHART
# ============================================================

def create_financial_impact_chart(summary):
    """Visualize detected, missed and false-alert amounts."""

    detected = validate_number(
        summary["detected_fraud_amount"],
        "Detected fraud amount",
    )

    missed = validate_number(
        summary["missed_fraud_amount"],
        "Missed fraud amount",
    )

    false_alert = validate_number(
        summary["false_alert_amount"],
        "False alert amount",
    )

    values = [
        detected,
        missed,
        false_alert,
    ]

    fig = go.Figure(
        go.Bar(
            x=[
                "Detected Fraud",
                "Missed Fraud",
                "False Alerts",
            ],
            y=values,
            marker_color=[
                COLORS["success"],
                COLORS["danger"],
                COLORS["warning"],
            ],
            text=[
                f"{value:,.2f}"
                for value in values
            ],
            textposition="outside",
            cliponaxis=False,
            hovertemplate=(
                "%{x}<br>"
                "Amount: %{y:,.2f}"
                "<extra></extra>"
            ),
        )
    )

    fig.update_yaxes(
        title="Transaction Amount (dataset units)",
        range=[0, max(max(values) * 1.25, 1)],
    )

    fig.update_layout(showlegend=False)

    return apply_chart_style(
        fig,
        "Financial Impact Analysis",
    )


# ============================================================
# 6. MODEL PERFORMANCE CHART
# ============================================================

def create_model_performance_chart(metrics):
    """Compare official model evaluation metrics."""

    metric_names = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "F2 Score",
        "ROC AUC",
        "Average Precision",
    ]

    metric_keys = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "f2_score",
        "roc_auc",
        "average_precision",
    ]

    values = [
        validate_number(
            metrics[key],
            key,
            maximum=1,
        ) * 100
        for key in metric_keys
    ]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=metric_names,
            orientation="h",
            marker_color=[
                COLORS["primary"],
                COLORS["secondary"],
                COLORS["success"],
                COLORS["info"],
                COLORS["warning"],
                "#A78BFA",
                "#14B8A6",
            ],
            text=[
                f"{value:.2f}%"
                for value in values
            ],
            textposition="outside",
            cliponaxis=False,
            hovertemplate=(
                "%{y}<br>"
                "Score: %{x:.4f}%"
                "<extra></extra>"
            ),
        )
    )

    fig.update_xaxes(
        title="Metric Score (%)",
        range=[0, 112],
        ticksuffix="%",
    )

    fig.update_yaxes(autorange="reversed")

    fig.update_layout(showlegend=False)

    return apply_chart_style(
        fig,
        "Model Performance Metrics",
        height=LARGE_CHART_HEIGHT,
    )


# ============================================================
# 7. GLOBAL SHAP FEATURE IMPORTANCE
# ============================================================

def create_global_shap_chart(features, top_n=15):
    """Visualize global SHAP feature importance."""

    top_n = validate_count(top_n, "Top N")

    if not 1 <= top_n <= 30:
        raise ValueError("Top N must be between 1 and 30.")

    if not features:
        return create_empty_chart(
            "Global SHAP Feature Importance",
            "No SHAP feature data available.",
        )

    rows = [
        (
            str(item["feature"]),
            validate_number(
                item["mean_absolute_shap"],
                "Mean absolute SHAP",
            ),
        )
        for item in features
    ]

    rows = sorted(
        rows,
        key=lambda item: item[1],
        reverse=True,
    )[:top_n]

    names = [item[0] for item in rows]
    values = [item[1] for item in rows]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=names,
            orientation="h",
            marker=dict(
                color=values,
                colorscale=[
                    [0, "#1E3A8A"],
                    [1, "#38BDF8"],
                ],
                showscale=False,
            ),
            hovertemplate=(
                "Feature: %{y}<br>"
                "Mean absolute SHAP: %{x:.8f}"
                "<extra></extra>"
            ),
        )
    )

    fig.update_xaxes(
        title="Mean Absolute SHAP Value",
        tickformat=".6f",
    )

    fig.update_yaxes(autorange="reversed")

    fig.update_layout(showlegend=False)

    return apply_chart_style(
        fig,
        "Global SHAP Feature Importance",
        height=max(400, 30 * len(rows) + 150),
    )


# ============================================================
# 8. LOCAL SHAP CONTRIBUTION CHART
# ============================================================

def create_local_shap_chart(explanation):
    """Visualize individual transaction contributions."""

    features = explanation["top_features"]

    if not features:
        return create_empty_chart(
            "Local SHAP Explanation",
            "No feature contributions available.",
        )

    rows = []

    for item in features:
        value = float(item["shap_value"])

        if not math.isfinite(value):
            raise ValueError("SHAP value must be finite.")

        rows.append(
            (str(item["feature"]), value)
        )

    rows.sort(
        key=lambda item: abs(item[1]),
        reverse=True,
    )

    names = [item[0] for item in rows]
    values = [item[1] for item in rows]

    colors = [
        COLORS["shap_positive"]
        if value > 0
        else COLORS["shap_negative"]
        if value < 0
        else COLORS["shap_neutral"]
        for value in values
    ]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=names,
            orientation="h",
            marker_color=colors,
            hovertemplate=(
                "Feature: %{y}<br>"
                "SHAP contribution: %{x:+.8f}"
                "<extra></extra>"
            ),
        )
    )

    fig.add_vline(
        x=0,
        line_color=COLORS["text"],
        line_width=1,
    )

    fig.update_xaxes(
        title="Contribution to Fraud Score",
        tickformat=".6f",
    )

    fig.update_yaxes(autorange="reversed")

    fig.update_layout(showlegend=False)

    return apply_chart_style(
        fig,
        "Local SHAP Contributions",
        height=max(400, 30 * len(rows) + 150),
    )


# ============================================================
# 9. FRAUD SCORE GAUGE
# ============================================================

def create_fraud_score_gauge(score, threshold):
    """Display an uncalibrated fraud score and threshold."""

    score = validate_number(
        score,
        "Fraud score",
        maximum=1,
    )

    threshold = validate_number(
        threshold,
        "Effective threshold",
        maximum=1,
    )

    bar_color = (
        COLORS["danger"]
        if score >= threshold
        else COLORS["success"]
    )

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number=dict(
                valueformat=".6f",
                font=dict(size=30),
            ),
            gauge=dict(
                axis=dict(
                    range=[0, 1],
                    tickformat=".1f",
                ),
                bar=dict(
                    color=bar_color,
                    thickness=0.3,
                ),
                bgcolor=COLORS["card_background"],
                borderwidth=1,
                bordercolor=COLORS["border"],
                steps=[
                    dict(
                        range=[0, threshold],
                        color="#14532D",
                    ),
                    dict(
                        range=[threshold, 1],
                        color="#7F1D1D",
                    ),
                ],
                threshold=dict(
                    line=dict(
                        color="#FFFFFF",
                        width=4,
                    ),
                    thickness=0.85,
                    value=threshold,
                ),
            ),
        )
    )

    fig.add_annotation(
        text=(
            f"Effective threshold: {threshold:.6f}"
            "<br>Uncalibrated model score"
        ),
        x=0.5,
        y=-0.10,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(
            size=12,
            color=COLORS["muted_text"],
        ),
    )

    return apply_chart_style(
        fig,
        "Fraud Score Gauge",
    )


# ============================================================
# 10. CHART CONFIGURATION
# ============================================================

def get_chart_config():
    """Return interactive Plotly display settings."""

    return {
        "displaylogo": False,
        "responsive": True,
        "scrollZoom": False,
        "displayModeBar": True,
        "toImageButtonOptions": {
            "format": "png",
            "filename": "fraudlens_chart",
            "scale": 2,
        },
    }


# ============================================================
# 11. AUTOMATED CHART TESTING
# ============================================================

def run_chart_tests():
    """Test chart generation using synthetic fixtures."""

    print("=" * 65)
    print("FRAUDLENS-AI INTERACTIVE CHART TESTING")
    print("=" * 65)

    # Synthetic test data only.
    # Production dashboard values will come from the API.

    metrics = {
        "true_negatives": 990,
        "false_positives": 10,
        "false_negatives": 2,
        "true_positives": 8,
        "accuracy": 998 / 1010,
        "precision": 8 / 18,
        "recall": 0.8,
        "f1_score": 16 / 28,
        "f2_score": 40 / 58,
        "roc_auc": 0.95,
        "average_precision": 0.82,
    }

    summary = {
        "detected_fraud_transactions": 8,
        "missed_fraud_transactions": 2,
        "detected_fraud_amount": 800.0,
        "missed_fraud_amount": 200.0,
        "false_alert_amount": 100.0,
    }

    global_features = [
        {
            "feature": "V14",
            "mean_absolute_shap": 0.003,
        },
        {
            "feature": "V17",
            "mean_absolute_shap": 0.002,
        },
        {
            "feature": "V12",
            "mean_absolute_shap": 0.001,
        },
    ]

    explanation = {
        "top_features": [
            {
                "feature": "V14",
                "shap_value": 0.15,
            },
            {
                "feature": "V17",
                "shap_value": -0.05,
            },
            {
                "feature": "V12",
                "shap_value": 0.02,
            },
        ],
    }

    original_metrics = deepcopy(metrics)
    original_summary = deepcopy(summary)
    original_features = deepcopy(global_features)
    original_explanation = deepcopy(explanation)

    tests = [
        (
            "Fraud distribution chart",
            lambda: create_fraud_distribution_chart(
                1000, 10
            ),
        ),
        (
            "Confusion matrix chart",
            lambda: create_confusion_matrix_chart(metrics),
        ),
        (
            "Fraud detection chart",
            lambda: create_fraud_detection_chart(summary),
        ),
        (
            "Financial impact chart",
            lambda: create_financial_impact_chart(summary),
        ),
        (
            "Model performance chart",
            lambda: create_model_performance_chart(metrics),
        ),
        (
            "Global SHAP chart",
            lambda: create_global_shap_chart(global_features),
        ),
        (
            "Local SHAP chart",
            lambda: create_local_shap_chart(explanation),
        ),
        (
            "Fraud score gauge",
            lambda: create_fraud_score_gauge(0.85, 0.25),
        ),
        (
            "Empty distribution handling",
            lambda: create_fraud_distribution_chart(0, 0),
        ),
        (
            "Empty SHAP handling",
            lambda: create_global_shap_chart([]),
        ),
    ]

    passed = 0

    for name, test in tests:
        fig = test()

        assert isinstance(fig, go.Figure)

        # Verify that the figure can be serialized.
        assert len(fig.to_json()) > 0

        print(f"[PASS] {name}")
        passed += 1

    # Verify chart values.

    distribution = create_fraud_distribution_chart(
        1000, 10
    )

    assert list(distribution.data[0].values) == [1000, 10]

    matrix = create_confusion_matrix_chart(metrics)

    assert [
        list(row)
        for row in matrix.data[0].customdata
    ] == [[990, 10], [2, 8]]

    gauge = create_fraud_score_gauge(0.85, 0.25)

    assert gauge.data[0].value == 0.85
    assert gauge.data[0].gauge.threshold.value == 0.25

    print("[PASS] Chart data accuracy")
    passed += 1

    # Verify invalid inputs are rejected.

    invalid_tests = [
        lambda: create_fraud_score_gauge(1.5, 0.25),
        lambda: create_fraud_distribution_chart(-1, 10),
        lambda: create_fraud_score_gauge(
            float("nan"), 0.25
        ),
    ]

    for invalid_test in invalid_tests:
        try:
            invalid_test()
        except ValueError:
            continue

        raise AssertionError(
            "Invalid chart input was accepted."
        )

    print("[PASS] Invalid input validation")
    passed += 1

    # Ensure chart functions do not modify input data.

    assert metrics == original_metrics
    assert summary == original_summary
    assert global_features == original_features
    assert explanation == original_explanation

    print("[PASS] Input data integrity")
    passed += 1

    total_tests = len(tests) + 3

    print("=" * 65)
    print(f"Tests passed: {passed}/{total_tests}")
    print("Interactive chart functions: 8")
    print("Chart serialization: VERIFIED")
    print("Input data integrity: VERIFIED")
    print("Model retrained: NO")
    print("Threshold changed: NO")
    print("Visual rendering: REQUIRES BROWSER CHECK")
    print()
    print("INTERACTIVE PLOTLY CHARTS: READY")
    print("=" * 65)


if __name__ == "__main__":
    run_chart_tests()