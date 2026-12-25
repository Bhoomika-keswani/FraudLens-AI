
"""
FraudLens-AI
Dashboard Utility Functions

Reusable formatting, validation, CSV processing,
sample generation and export utilities.
"""

# ============================================================
# IMPORTS
# ============================================================

import io
import csv
import math

from collections.abc import Mapping
from numbers import Real

import numpy as np
import pandas as pd

from dashboard.config import (
    FEATURE_NAMES,
    PCA_FEATURES,
    MAX_BATCH_SIZE,
    MAX_UPLOAD_SIZE_BYTES,
    DECIMAL_PLACES,
    SCORE_DECIMAL_PLACES,
    SHAP_DECIMAL_PLACES,
)


# ============================================================
# CUSTOM EXCEPTION
# ============================================================

class DashboardValidationError(ValueError):
    """Raised when dashboard input is invalid."""

    pass


# ============================================================
# 1. NUMERIC VALIDATION
# ============================================================

def validate_numeric(value, field_name="Value"):
    """Validate a finite numeric value."""

    if isinstance(value, (bool, np.bool_)):
        raise DashboardValidationError(
            f"{field_name} must be numeric, not boolean."
        )

    if not isinstance(value, Real):
        raise DashboardValidationError(
            f"{field_name} must be numeric."
        )

    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError) as error:
        raise DashboardValidationError(
            f"{field_name} is not a valid number."
        ) from error

    if not math.isfinite(number):
        raise DashboardValidationError(
            f"{field_name} must be finite."
        )

    return number


# ============================================================
# 2. FORMATTING UTILITIES
# ============================================================

def format_number(value, decimals=0):
    """Format a number with thousands separators."""

    number = validate_numeric(value)

    return f"{number:,.{decimals}f}"


def format_amount(value):
    """Format historical transaction amounts."""

    return format_number(
        value,
        DECIMAL_PLACES,
    )


def format_percentage(value, decimals=2):
    """Convert a ratio into a percentage."""

    number = validate_numeric(value)

    return f"{number * 100:.{decimals}f}%"


def format_score(value):
    """Format an uncalibrated fraud score."""

    score = validate_numeric(
        value,
        "Fraud score",
    )

    if not 0 <= score <= 1:
        raise DashboardValidationError(
            "Fraud score must be between 0 and 1."
        )

    return f"{score:.{SCORE_DECIMAL_PLACES}f}"


def format_shap_value(value):
    """Format a signed SHAP contribution."""

    number = validate_numeric(
        value,
        "SHAP value",
    )

    return f"{number:+.{SHAP_DECIMAL_PLACES}f}"


def format_processing_time(value):
    """Format processing time in milliseconds."""

    number = validate_numeric(
        value,
        "Processing time",
    )

    if number < 0:
        raise DashboardValidationError(
            "Processing time cannot be negative."
        )

    return f"{number:,.2f} ms"


# ============================================================
# 3. TRANSACTION ID VALIDATION
# ============================================================

def validate_transaction_id(value):
    """Validate an optional transaction identifier."""

    if value is None:
        return None

    if not isinstance(value, str):
        raise DashboardValidationError(
            "Transaction ID must be a string."
        )

    value = value.strip()

    if not value:
        raise DashboardValidationError(
            "Transaction ID cannot be empty."
        )

    if len(value) > 100:
        raise DashboardValidationError(
            "Transaction ID cannot exceed 100 characters."
        )

    return value


# ============================================================
# 4. SINGLE TRANSACTION VALIDATION
# ============================================================

def validate_transaction(transaction):
    """Validate and normalize a raw transaction."""

    if not isinstance(transaction, Mapping):
        raise DashboardValidationError(
            "Transaction must be a dictionary."
        )

    missing_features = [
        feature
        for feature in FEATURE_NAMES
        if feature not in transaction
    ]

    if missing_features:
        raise DashboardValidationError(
            "Missing required features: "
            + ", ".join(missing_features)
        )

    allowed_fields = set(FEATURE_NAMES)
    allowed_fields.add("transaction_id")

    unexpected_fields = [
        field
        for field in transaction
        if field not in allowed_fields
    ]

    if unexpected_fields:
        raise DashboardValidationError(
            "Unexpected fields: "
            + ", ".join(map(str, unexpected_fields))
        )

    validated = {}

    for feature in FEATURE_NAMES:

        value = validate_numeric(
            transaction[feature],
            feature,
        )

        if feature in ("Time", "Amount") and value < 0:
            raise DashboardValidationError(
                f"{feature} cannot be negative."
            )

        validated[feature] = value

    transaction_id = validate_transaction_id(
        transaction.get("transaction_id")
    )

    if transaction_id is not None:
        validated["transaction_id"] = transaction_id

    return validated


# ============================================================
# 5. SYNTHETIC SAMPLE TRANSACTION
# ============================================================

def create_sample_transaction(
    amount=150.0,
    time=3600.0,
    transaction_id="DEMO-001",
):
    """
    Create a synthetic transaction for demonstration.

    This is not a real banking transaction and does
    not guarantee a particular prediction.
    """

    transaction = {
        feature: 0.0
        for feature in PCA_FEATURES
    }

    transaction["Time"] = time
    transaction["Amount"] = amount
    transaction["transaction_id"] = transaction_id

    return validate_transaction(transaction)


# ============================================================
# 6. CSV FILE READING
# ============================================================

def read_uploaded_csv(uploaded_file):
    """Read a CSV upload without modifying the file."""

    if uploaded_file is None:
        raise DashboardValidationError(
            "Please upload a CSV file."
        )

    filename = getattr(
        uploaded_file,
        "name",
        "transactions.csv",
    )

    if not filename.lower().endswith(".csv"):
        raise DashboardValidationError(
            "Only CSV files are supported."
        )

    try:
        if hasattr(uploaded_file, "getvalue"):
            content = uploaded_file.getvalue()
        else:
            content = uploaded_file.read()

    except (OSError, ValueError) as error:
        raise DashboardValidationError(
            "Unable to read uploaded file."
        ) from error

    if not isinstance(content, bytes):
        raise DashboardValidationError(
            "CSV upload must contain binary file data."
        )

    if not content:
        raise DashboardValidationError(
            "Uploaded CSV file is empty."
        )

    if len(content) > MAX_UPLOAD_SIZE_BYTES:
        raise DashboardValidationError(
            "CSV file exceeds the allowed upload size."
        )

    try:
        text = content.decode("utf-8-sig")

        reader = csv.reader(
            io.StringIO(text, newline=""),
            strict=True,
        )

        header = next(reader)

        normalized_header = [
            column.strip()
            for column in header
        ]

        if len(normalized_header) != len(
            set(normalized_header)
        ):
            raise DashboardValidationError(
                "Duplicate CSV column names detected."
            )

        row_count = 0

        for row in reader:

            if not row:
                continue

            if len(row) != len(header):
                raise DashboardValidationError(
                    f"Invalid column count near CSV "
                    f"line {reader.line_num}."
                )

            row_count += 1

            if row_count > MAX_BATCH_SIZE:
                raise DashboardValidationError(
                    f"Maximum {MAX_BATCH_SIZE} "
                    "transactions are allowed."
                )

        dataframe = pd.read_csv(
            io.StringIO(text),
            dtype=str,
            keep_default_na=False,
            on_bad_lines="error",
        )

    except DashboardValidationError:
        raise

    except (
        UnicodeDecodeError,
        StopIteration,
        csv.Error,
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
    ) as error:

        raise DashboardValidationError(
            "Invalid or unreadable CSV file."
        ) from error

    dataframe.columns = normalized_header

    return dataframe


# ============================================================
# 7. BATCH DATAFRAME VALIDATION
# ============================================================

def validate_batch_dataframe(dataframe):
    """
    Validate uploaded transaction data.

    The original DataFrame remains unchanged.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise DashboardValidationError(
            "Input must be a pandas DataFrame."
        )

    if dataframe.empty:
        raise DashboardValidationError(
            "No transactions found."
        )

    if len(dataframe) > MAX_BATCH_SIZE:
        raise DashboardValidationError(
            f"Maximum {MAX_BATCH_SIZE} "
            "transactions are allowed."
        )

    validated = dataframe.copy(deep=True)

    validated.columns = [
        str(column).strip()
        for column in validated.columns
    ]

    if validated.columns.duplicated().any():
        raise DashboardValidationError(
            "Duplicate column names detected."
        )

    missing_features = [
        feature
        for feature in FEATURE_NAMES
        if feature not in validated.columns
    ]

    if missing_features:
        raise DashboardValidationError(
            "Missing required columns: "
            + ", ".join(missing_features)
        )

    allowed_columns = set(FEATURE_NAMES)
    allowed_columns.add("transaction_id")

    unexpected_columns = [
        column
        for column in validated.columns
        if column not in allowed_columns
    ]

    if unexpected_columns:
        raise DashboardValidationError(
            "Unexpected columns: "
            + ", ".join(unexpected_columns)
        )

    # Validate all 30 numeric features.

    for feature in FEATURE_NAMES:

        column = validated[feature]

        boolean_mask = column.map(
            lambda value: isinstance(
                value,
                (bool, np.bool_),
            )
        )

        if boolean_mask.any():
            raise DashboardValidationError(
                f"Boolean values found in {feature}."
            )

        numeric = pd.to_numeric(
            column,
            errors="coerce",
        )

        if numeric.isna().any():

            invalid_rows = (
                np.flatnonzero(
                    numeric.isna().to_numpy()
                )[:5] + 1
            ).tolist()

            raise DashboardValidationError(
                f"Missing or invalid numeric values "
                f"in {feature}. "
                f"Data rows: {invalid_rows}"
            )

        numeric = numeric.astype("float64")

        if not np.isfinite(
            numeric.to_numpy()
        ).all():

            raise DashboardValidationError(
                f"Non-finite values found in {feature}."
            )

        if feature in ("Time", "Amount"):

            if (numeric < 0).any():
                raise DashboardValidationError(
                    f"{feature} contains negative values."
                )

        validated[feature] = numeric

    # Validate optional transaction identifiers.

    if "transaction_id" in validated.columns:

        identifiers = []

        for value in validated["transaction_id"]:

            identifiers.append(
                validate_transaction_id(value)
            )

        validated["transaction_id"] = identifiers

    else:

        validated["transaction_id"] = [
            f"BATCH-{index + 1:04d}"
            for index in range(len(validated))
        ]

    return validated[
        ["transaction_id", *FEATURE_NAMES]
    ].reset_index(drop=True)


# ============================================================
# 8. BATCH API PAYLOAD
# ============================================================

def prepare_batch_payload(dataframe):
    """Convert validated CSV rows into an API payload."""

    validated = validate_batch_dataframe(
        dataframe
    )

    transactions = []

    for record in validated.to_dict(
        orient="records"
    ):

        transactions.append(
            validate_transaction(record)
        )

    return {
        "transactions": transactions,
    }


# ============================================================
# 9. CSV TEMPLATE GENERATION
# ============================================================

def create_csv_template(number_of_rows=3):
    """Generate a synthetic CSV upload template."""

    if (
        isinstance(number_of_rows, bool)
        or not isinstance(number_of_rows, int)
        or not 1 <= number_of_rows <= MAX_BATCH_SIZE
    ):

        raise DashboardValidationError(
            "Invalid template row count."
        )

    transactions = []

    for index in range(number_of_rows):

        transaction = create_sample_transaction(
            amount=150.0 + index * 50.0,
            time=3600.0 + index * 60.0,
            transaction_id=f"DEMO-{index + 1:03d}",
        )

        transactions.append(transaction)

    dataframe = pd.DataFrame(transactions)

    return dataframe[
        ["transaction_id", *FEATURE_NAMES]
    ]


# ============================================================
# 10. PREDICTION RESULTS PROCESSING
# ============================================================

def predictions_to_dataframe(predictions):
    """Convert API predictions into a DataFrame."""

    if not isinstance(predictions, list):
        raise DashboardValidationError(
            "Predictions must be a list."
        )

    if not predictions:
        return pd.DataFrame()

    required_fields = [
        "prediction",
        "prediction_label",
        "fraud_score",
        "risk_level",
        "processing_time_ms",
    ]

    records = []

    for prediction in predictions:

        if not isinstance(prediction, Mapping):
            raise DashboardValidationError(
                "Invalid prediction record."
            )

        for field in required_fields:

            if field not in prediction:
                raise DashboardValidationError(
                    f"Missing prediction field: {field}"
                )

        predicted_class = prediction["prediction"]

        if (
            isinstance(predicted_class, bool)
            or not isinstance(predicted_class, int)
            or predicted_class not in (0, 1)
        ):

            raise DashboardValidationError(
                "Invalid prediction class."
            )

        expected_label = (
            "Fraud"
            if predicted_class == 1
            else "Legitimate"
        )

        if prediction["prediction_label"] != expected_label:
            raise DashboardValidationError(
                "Prediction label does not match class."
            )

        score = validate_numeric(
            prediction["fraud_score"],
            "Fraud score",
        )

        if not 0 <= score <= 1:
            raise DashboardValidationError(
                "Invalid fraud score."
            )

        risk = prediction["risk_level"]

        if risk not in ("Low", "Medium", "High"):
            raise DashboardValidationError(
                "Invalid risk level."
            )

        processing_time = validate_numeric(
            prediction["processing_time_ms"],
            "Processing time",
        )

        if processing_time < 0:
            raise DashboardValidationError(
                "Invalid processing time."
            )

        records.append({
            "Transaction ID": validate_transaction_id(
                prediction.get("transaction_id")
            ),
            "Prediction": predicted_class,
            "Prediction Label": expected_label,
            "Fraud Score": score,
            "Risk Level": risk,
            "Processing Time (ms)": processing_time,
        })

    return pd.DataFrame(records)


# ============================================================
# 11. CSV EXPORT
# ============================================================

def protect_csv_cell(value):
    """
    Reduce spreadsheet formula injection risk
    for exported text cells.
    """

    if isinstance(value, str):

        stripped = value.lstrip()

        if stripped.startswith(
            ("=", "+", "-", "@")
        ) or value.startswith(
            ("\t", "\r", "\n")
        ):

            return "'" + value

    return value


def dataframe_to_csv_bytes(dataframe):
    """Convert a DataFrame into downloadable CSV bytes."""

    if not isinstance(dataframe, pd.DataFrame):
        raise DashboardValidationError(
            "Export requires a pandas DataFrame."
        )

    safe_dataframe = dataframe.copy(deep=True)

    for column in safe_dataframe.columns:

        safe_dataframe[column] = (
            safe_dataframe[column].map(
                protect_csv_cell
            )
        )

    safe_dataframe.columns = [
        protect_csv_cell(str(column))
        for column in safe_dataframe.columns
    ]

    return safe_dataframe.to_csv(
        index=False
    ).encode("utf-8-sig")


# ============================================================
# 12. AUTOMATED UTILITY TESTS
# ============================================================

def run_utility_tests():
    """Test utility functions using synthetic data."""

    print("=" * 65)
    print("FRAUDLENS-AI DASHBOARD UTILITY TESTING")
    print("=" * 65)

    passed = 0

    def check(name, condition):

        nonlocal passed

        if not condition:
            raise AssertionError(
                f"Test failed: {name}"
            )

        passed += 1

        print(f"[PASS] {name}")

    def check_rejected(name, function):

        try:
            function()

        except DashboardValidationError:

            check(name, True)

        else:

            raise AssertionError(
                f"Invalid input accepted: {name}"
            )

    # Test 1: Number formatting.

    check(
        "Number formatting",
        format_number(42559) == "42,559",
    )

    # Test 2: Amount formatting.

    check(
        "Amount formatting",
        format_amount(6001.87) == "6,001.87",
    )

    # Test 3: Percentage formatting.

    check(
        "Percentage formatting",
        format_percentage(0.788732) == "78.87%",
    )

    # Test 4: Fraud score formatting.

    check(
        "Fraud score formatting",
        format_score(0.00006618) == "0.000066",
    )

    # Test 5: SHAP formatting.

    check(
        "SHAP formatting",
        format_shap_value(-0.0004)
        == "-0.00040000",
    )

    # Test 6: Processing time formatting.

    check(
        "Processing time formatting",
        format_processing_time(24.5)
        == "24.50 ms",
    )

    # Test 7: Synthetic sample.

    sample = create_sample_transaction()

    check(
        "Synthetic transaction generation",
        all(
            feature in sample
            for feature in FEATURE_NAMES
        ) and sample["Amount"] == 150.0,
    )

    # Test 8: Valid transaction.

    check(
        "Single transaction validation",
        validate_transaction(sample) == sample,
    )

    # Test 9: Negative amount.

    check_rejected(
        "Negative amount rejection",
        lambda: validate_transaction({
            **sample,
            "Amount": -100.0,
        }),
    )

    # Test 10: Negative time.

    check_rejected(
        "Negative time rejection",
        lambda: validate_transaction({
            **sample,
            "Time": -1.0,
        }),
    )

    # Test 11: Missing feature.

    incomplete = sample.copy()
    incomplete.pop("V14")

    check_rejected(
        "Missing feature rejection",
        lambda: validate_transaction(incomplete),
    )

    # Test 12: Infinite value.

    check_rejected(
        "Infinite value rejection",
        lambda: validate_transaction({
            **sample,
            "V1": float("inf"),
        }),
    )

    # Test 13: NaN value.

    check_rejected(
        "NaN rejection",
        lambda: validate_transaction({
            **sample,
            "V2": float("nan"),
        }),
    )

    # Test 14: Boolean input.

    check_rejected(
        "Boolean input rejection",
        lambda: validate_transaction({
            **sample,
            "Amount": True,
        }),
    )

    # Test 15: Unexpected input.

    check_rejected(
        "Unexpected field rejection",
        lambda: validate_transaction({
            **sample,
            "Class": 1,
        }),
    )

    # Test 16: CSV template.

    template = create_csv_template(3)

    check(
        "CSV template generation",
        template.shape == (3, 31),
    )

    # Test 17: CSV export.

    csv_bytes = dataframe_to_csv_bytes(
        template
    )

    check(
        "CSV byte export",
        isinstance(csv_bytes, bytes)
        and len(csv_bytes) > 0,
    )

    # Test 18: CSV reading.

    uploaded = io.BytesIO(csv_bytes)
    uploaded.name = "transactions.csv"

    loaded = read_uploaded_csv(uploaded)

    check(
        "CSV upload reading",
        loaded.shape == (3, 31),
    )

    # Test 19: Batch validation.

    validated = validate_batch_dataframe(
        loaded
    )

    check(
        "Batch dataframe validation",
        validated.shape == (3, 31),
    )

    # Test 20: Batch API payload.

    payload = prepare_batch_payload(loaded)

    check(
        "Batch API payload generation",
        len(payload["transactions"]) == 3,
    )

    # Test 21: Automatic transaction IDs.

    without_ids = template.drop(
        columns=["transaction_id"]
    )

    auto_ids = validate_batch_dataframe(
        without_ids
    )

    check(
        "Automatic transaction ID generation",
        auto_ids.iloc[0]["transaction_id"]
        == "BATCH-0001",
    )

    # Test 22: Empty dataframe.

    check_rejected(
        "Empty batch rejection",
        lambda: validate_batch_dataframe(
            pd.DataFrame()
        ),
    )

    # Test 23: Missing CSV column.

    check_rejected(
        "Missing CSV column rejection",
        lambda: validate_batch_dataframe(
            template.drop(columns=["V17"])
        ),
    )

    # Test 24: Invalid CSV numeric value.

    invalid = template.astype(object)
    invalid.loc[0, "Amount"] = "invalid"

    check_rejected(
        "Invalid CSV numeric value rejection",
        lambda: validate_batch_dataframe(
            invalid
        ),
    )

    # Test 25: Oversized batch.

    oversized = pd.concat(
        [template] * (MAX_BATCH_SIZE // 3 + 1),
        ignore_index=True,
    )

    check_rejected(
        "Oversized batch rejection",
        lambda: validate_batch_dataframe(
            oversized
        ),
    )

    # Test 26: Prediction dataframe.

    predictions = [{
        "transaction_id": "DEMO-001",
        "prediction": 0,
        "prediction_label": "Legitimate",
        "fraud_score": 0.000066,
        "risk_level": "Low",
        "processing_time_ms": 24.5,
    }]

    results = predictions_to_dataframe(
        predictions
    )

    check(
        "Prediction results conversion",
        results.shape == (1, 6),
    )

    # Test 27: CSV formula protection.

    check(
        "CSV formula injection protection",
        protect_csv_cell("=1+1") == "'=1+1",
    )

    # Test 28: Original data integrity.

    original = template.copy(deep=True)

    validate_batch_dataframe(template)

    dataframe_to_csv_bytes(template)

    check(
        "Original dataframe integrity",
        template.equals(original),
    )

    # Test 29: Duplicate CSV columns.

    duplicate = io.BytesIO(
        b"Time,Time,Amount\n1,2,3\n"
    )

    duplicate.name = "duplicate.csv"

    check_rejected(
        "Duplicate CSV column rejection",
        lambda: read_uploaded_csv(duplicate),
    )

    # Test 30: Empty CSV file.

    empty = io.BytesIO(b"")
    empty.name = "empty.csv"

    check_rejected(
        "Empty CSV file rejection",
        lambda: read_uploaded_csv(empty),
    )

    # ========================================================
    # FINAL TEST SUMMARY
    # ========================================================

    print("=" * 65)
    print(f"Tests passed: {passed}/30")
    print("Numeric formatting: VERIFIED")
    print("Transaction validation: VERIFIED")
    print("CSV upload validation: VERIFIED")
    print("Batch API preparation: VERIFIED")
    print("CSV export: VERIFIED")
    print("Input data integrity: VERIFIED")
    print("Model retrained: NO")
    print("Threshold changed: NO")
    print()
    print("DASHBOARD UTILITY FUNCTIONS: READY")
    print("=" * 65)


# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    run_utility_tests()
