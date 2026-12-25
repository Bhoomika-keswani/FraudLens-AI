
# ==========================================
# FraudLens-AI
# Data Preprocessing
# ==========================================

import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler


# ==========================================
# 1. Project Paths
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "raw" / "creditcard.csv"

PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


# ==========================================
# 2. Load Dataset
# ==========================================

print("=" * 60)
print("FRAUDLENS-AI - DATA PREPROCESSING")
print("=" * 60)

df = pd.read_csv(DATA_PATH)

original_rows = len(df)

print("\nDataset loaded successfully!")
print("Original shape:", df.shape)


# ==========================================
# 3. Data Validation
# ==========================================

print("\n--- Data Validation ---")

expected_columns = [
    "Time",
    *[f"V{i}" for i in range(1, 29)],
    "Amount",
    "Class"
]

if set(df.columns) != set(expected_columns):
    raise ValueError("Unexpected dataset columns!")

df = df[expected_columns]

missing_values = df.isnull().sum().sum()

print("Missing values:", missing_values)

if missing_values > 0:
    raise ValueError("Dataset contains missing values!")

if not np.isfinite(df.to_numpy()).all():
    raise ValueError("Dataset contains invalid numeric values!")

if set(df["Class"].unique()) != {0, 1}:
    raise ValueError("Unexpected target classes!")

if (df["Amount"] < 0).any():
    raise ValueError("Negative transaction amounts detected!")

if (df["Time"] < 0).any():
    raise ValueError("Negative transaction times detected!")

print("Data validation passed!")


# ==========================================
# 4. Duplicate Handling
# ==========================================

print("\n--- Duplicate Handling ---")

duplicate_count = df.duplicated().sum()

print("Duplicate rows found:", duplicate_count)

df = df.drop_duplicates().reset_index(drop=True)

print("Duplicate rows removed:", duplicate_count)
print("Shape after cleaning:", df.shape)

# Check identical features with different labels
feature_columns = [
    column for column in df.columns
    if column != "Class"
]

if df.duplicated(subset=feature_columns).any():
    raise ValueError(
        "Identical features with conflicting labels found. "
        "Investigate before splitting."
    )


# ==========================================
# 5. Class Distribution After Cleaning
# ==========================================

print("\n--- Class Distribution After Cleaning ---")

print(df["Class"].value_counts().sort_index())

print("\nClass percentages:")

print(
    df["Class"]
    .value_counts(normalize=True)
    .sort_index() * 100
)


# ==========================================
# 6. Separate Features and Target
# ==========================================

X = df.drop(columns=["Class"])
y = df["Class"].astype(int)

print("\n--- Features and Target ---")

print("Features shape:", X.shape)
print("Target shape:", y.shape)
print("Number of input features:", X.shape[1])


# ==========================================
# 7. Train, Validation and Test Split
# ==========================================

# Training: 70%
# Validation: 15%
# Testing: 15%

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=y_temp
)

print("\n--- Dataset Splitting ---")

print("Training features:", X_train.shape)
print("Validation features:", X_val.shape)
print("Testing features:", X_test.shape)


# ==========================================
# 8. Verify Class Distribution
# ==========================================

def display_distribution(name, labels):

    counts = labels.value_counts().sort_index()

    print(f"\n{name} Dataset")
    print("Total transactions:", len(labels))
    print("Legitimate:", counts.get(0, 0))
    print("Fraudulent:", counts.get(1, 0))
    print(f"Fraud percentage: {labels.mean() * 100:.4f}%")


display_distribution("Training", y_train)
display_distribution("Validation", y_val)
display_distribution("Testing", y_test)


# ==========================================
# 9. Feature Scaling
# ==========================================

print("\n--- Feature Scaling ---")

# V1-V28 are already PCA-transformed features.
# Scale Time and Amount for the baseline models.

columns_to_scale = ["Time", "Amount"]

scaler = RobustScaler()

# Fit only on training data
scaler.fit(X_train[columns_to_scale])

X_train = X_train.copy()
X_val = X_val.copy()
X_test = X_test.copy()

# Apply the same scaler to all datasets

X_train[columns_to_scale] = scaler.transform(
    X_train[columns_to_scale]
)

X_val[columns_to_scale] = scaler.transform(
    X_val[columns_to_scale]
)

X_test[columns_to_scale] = scaler.transform(
    X_test[columns_to_scale]
)

print("Time and Amount scaled successfully!")
print("Scaler fitted on training data only.")


# ==========================================
# 10. Save Processed Datasets
# ==========================================

print("\n--- Saving Processed Data ---")

datasets = {
    "X_train": X_train,
    "X_val": X_val,
    "X_test": X_test,
    "y_train": y_train,
    "y_val": y_val,
    "y_test": y_test
}

for name, dataset in datasets.items():

    file_path = PROCESSED_DIR / f"{name}.csv"

    dataset.to_csv(file_path, index=False)

    print(f"Saved: {name}.csv")


# ==========================================
# 11. Save Scaler and Feature Metadata
# ==========================================

scaler_path = MODELS_DIR / "robust_scaler.joblib"

joblib.dump(scaler, scaler_path)

metadata = {
    "feature_names": X.columns.tolist(),
    "scaled_columns": columns_to_scale,
    "target_column": "Class",
    "random_state": RANDOM_STATE
}

joblib.dump(
    metadata,
    MODELS_DIR / "preprocessing_metadata.joblib"
)

print("\nScaler saved successfully!")
print("Feature metadata saved successfully!")


# ==========================================
# 12. Save Preprocessing Report
# ==========================================

report = f"""
FRAUDLENS-AI
DATA PREPROCESSING REPORT
========================================

Original transactions: {original_rows}
Duplicate rows removed: {duplicate_count}
Cleaned transactions: {len(df)}
Missing values: {missing_values}

INPUT FEATURES
Total features: {X.shape[1]}
Target variable: Class
Class 0: Legitimate
Class 1: Fraudulent

DATA SPLITTING
Training samples: {len(X_train)}
Validation samples: {len(X_val)}
Testing samples: {len(X_test)}

FRAUD DISTRIBUTION
Training fraud cases: {int(y_train.sum())}
Validation fraud cases: {int(y_val.sum())}
Testing fraud cases: {int(y_test.sum())}

SCALING
Method: RobustScaler
Scaled columns: Time, Amount
Scaler fitted on training data only.

CLASS IMBALANCE
Original class proportions preserved.
No oversampling applied.
Class imbalance will be handled during
model training.

Random state: {RANDOM_STATE}

========================================
"""

report_path = REPORTS_DIR / "preprocessing_summary.txt"

report_path.write_text(report, encoding="utf-8")


# ==========================================
# 13. Final Output
# ==========================================

print("\n" + "=" * 60)
print("DATA PREPROCESSING COMPLETED SUCCESSFULLY!")
print("=" * 60)

print("\nProcessed datasets saved in:")
print(PROCESSED_DIR)

print("\nScaler and metadata saved in:")
print(MODELS_DIR)

print("\nNext Phase: Baseline Machine Learning")
