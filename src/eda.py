
# ==========================================
# FraudLens-AI
# Exploratory Data Analysis (EDA)
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


# ==========================================
# 1. Project Paths
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "raw" / "creditcard.csv"

REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


# ==========================================
# 2. Load Dataset
# ==========================================

print("=" * 60)
print("FRAUDLENS-AI - EXPLORATORY DATA ANALYSIS")
print("=" * 60)

df = pd.read_csv(DATA_PATH)

print("\nDataset loaded successfully!")


# ==========================================
# 3. Dataset Overview
# ==========================================

print("\n--- First Five Transactions ---")
print(df.head())

print("\n--- Last Five Transactions ---")
print(df.tail())

print("\n--- Dataset Dimensions ---")
print("Total transactions:", df.shape[0])
print("Total columns:", df.shape[1])

print("\n--- Column Names ---")
print(df.columns.tolist())

print("\n--- Dataset Information ---")
df.info()

print("\n--- Data Types ---")
print(df.dtypes)


# ==========================================
# 4. Missing Values Analysis
# ==========================================

print("\n--- Missing Values ---")

missing_values = df.isnull().sum()

print(missing_values)
print("Total missing values:", missing_values.sum())


# ==========================================
# 5. Duplicate Transactions
# ==========================================

print("\n--- Duplicate Transactions ---")

duplicates = df.duplicated().sum()

print("Total duplicate rows:", duplicates)

duplicate_percentage = (duplicates / len(df)) * 100

print(f"Duplicate percentage: {duplicate_percentage:.4f}%")


# ==========================================
# 6. Statistical Analysis
# ==========================================

print("\n--- Statistical Summary ---")

statistics = df.describe().T

print(statistics)

statistics.to_csv(REPORTS_DIR / "statistical_summary.csv")


# ==========================================
# 7. Class Distribution
# ==========================================

print("\n--- Class Distribution ---")

class_counts = df["Class"].value_counts().sort_index()

print(class_counts)

legitimate = class_counts.get(0, 0)
fraudulent = class_counts.get(1, 0)

total = len(df)

legitimate_percentage = (legitimate / total) * 100
fraud_percentage = (fraudulent / total) * 100

print("\nTotal transactions:", total)
print("Legitimate transactions:", legitimate)
print("Fraudulent transactions:", fraudulent)

print(f"Legitimate percentage: {legitimate_percentage:.4f}%")
print(f"Fraud percentage: {fraud_percentage:.4f}%")

if fraudulent > 0:
    print(f"Imbalance ratio: {legitimate / fraudulent:.2f}:1")


# ==========================================
# 8. Transaction Amount Analysis
# ==========================================

print("\n--- Transaction Amount Analysis ---")

print(f"Minimum amount: {df['Amount'].min():.2f}")
print(f"Maximum amount: {df['Amount'].max():.2f}")
print(f"Average amount: {df['Amount'].mean():.2f}")
print(f"Median amount: {df['Amount'].median():.2f}")
print(f"Total transaction amount: {df['Amount'].sum():.2f}")

print("\n--- Amount Analysis by Class ---")

amount_summary = df.groupby("Class")["Amount"].agg(
    ["count", "min", "max", "mean", "median", "sum"]
)

print(amount_summary)

amount_summary.to_csv(REPORTS_DIR / "amount_summary.csv")


# ==========================================
# 9. Transaction Time Analysis
# ==========================================

print("\n--- Transaction Time Analysis ---")

print(f"Minimum time: {df['Time'].min():.2f} seconds")
print(f"Maximum time: {df['Time'].max():.2f} seconds")

# Convert elapsed seconds into hours
df["Hour"] = df["Time"] / 3600

print(f"Dataset duration: {df['Hour'].max():.2f} hours")


# ==========================================
# 10. Feature Correlation
# ==========================================

print("\n--- Feature Correlation with Fraud ---")

correlation_matrix = df.drop(columns=["Hour"]).corr()

fraud_correlation = (
    correlation_matrix["Class"]
    .drop("Class")
    .sort_values(ascending=False)
)

print(fraud_correlation)

fraud_correlation.to_csv(
    REPORTS_DIR / "fraud_correlations.csv"
)


# ==========================================
# 11. Visualization: Class Distribution
# ==========================================

plt.figure(figsize=(8, 6))

ax = sns.countplot(
    data=df,
    x="Class",
    hue="Class",
    palette=["#16a34a", "#dc2626"],
    legend=False
)

plt.title("Credit Card Transaction Class Distribution")
plt.xlabel("Transaction Class")
plt.ylabel("Number of Transactions")
plt.xticks([0, 1], ["Legitimate", "Fraudulent"])

for container in ax.containers:
    ax.bar_label(container, fmt="%d")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "01_class_distribution.png",
    dpi=300
)

plt.close()


# ==========================================
# 12. Visualization: Fraud Percentage
# ==========================================

plt.figure(figsize=(8, 7))

plt.pie(
    [legitimate, fraudulent],
    labels=["Legitimate", "Fraudulent"],
    autopct="%1.3f%%",
    colors=["#16a34a", "#dc2626"],
    explode=[0, 0.12],
    startangle=90
)

plt.title("Legitimate vs Fraudulent Transactions")
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "02_fraud_percentage.png",
    dpi=300
)

plt.close()


# ==========================================
# 13. Visualization: Transaction Amount
# ==========================================

plt.figure(figsize=(10, 6))

sns.histplot(
    data=df,
    x="Amount",
    bins=100,
    color="#2563eb"
)

plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")

# Log scale improves visibility of rare amounts
plt.yscale("log")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "03_amount_distribution.png",
    dpi=300
)

plt.close()


# ==========================================
# 14. Visualization: Amount by Class
# ==========================================

plt.figure(figsize=(9, 6))

sns.boxplot(
    data=df,
    x="Class",
    y="Amount",
    hue="Class",
    palette=["#16a34a", "#dc2626"],
    legend=False,
    showfliers=False
)

plt.title("Transaction Amount by Class")
plt.xlabel("Transaction Class")
plt.ylabel("Transaction Amount")
plt.xticks([0, 1], ["Legitimate", "Fraudulent"])

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "04_amount_by_class.png",
    dpi=300
)

plt.close()


# ==========================================
# 15. Visualization: Transaction Time
# ==========================================

plt.figure(figsize=(12, 6))

sns.histplot(
    data=df,
    x="Hour",
    hue="Class",
    bins=48,
    element="step",
    stat="density",
    common_norm=False,
    fill=False,
    palette={0: "#16a34a", 1: "#dc2626"}
)

plt.title("Transaction Time Distribution by Class")
plt.xlabel("Elapsed Time (Hours)")
plt.ylabel("Density")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "05_transaction_time.png",
    dpi=300
)

plt.close()


# ==========================================
# 16. Visualization: Correlation Heatmap
# ==========================================

plt.figure(figsize=(18, 14))

sns.heatmap(
    correlation_matrix,
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    annot=False
)

plt.title("Feature Correlation Heatmap")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "06_correlation_heatmap.png",
    dpi=300
)

plt.close()


# ==========================================
# 17. Visualization: Top Fraud Correlations
# ==========================================

top_features = (
    fraud_correlation.abs()
    .nlargest(10)
    .index
)

top_correlations = (
    fraud_correlation.loc[top_features]
    .sort_values()
)

colors = [
    "#dc2626" if value < 0 else "#2563eb"
    for value in top_correlations
]

plt.figure(figsize=(10, 7))

plt.barh(
    top_correlations.index,
    top_correlations.values,
    color=colors
)

plt.axvline(0, color="black", linewidth=1)

plt.title("Top 10 Features Correlated with Fraud")
plt.xlabel("Pearson Correlation with Class")
plt.ylabel("Features")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "07_top_fraud_correlations.png",
    dpi=300
)

plt.close()


# ==========================================
# 18. Visualization: Fraudulent Amounts
# ==========================================

fraud_data = df[df["Class"] == 1]

plt.figure(figsize=(10, 6))

sns.histplot(
    data=fraud_data,
    x="Amount",
    bins=40,
    color="#dc2626"
)

plt.title("Fraudulent Transaction Amount Distribution")
plt.xlabel("Fraudulent Transaction Amount")
plt.ylabel("Frequency")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "08_fraud_amount_distribution.png",
    dpi=300
)

plt.close()


# ==========================================
# 19. Save EDA Summary Report
# ==========================================

summary = f"""
FRAUDLENS-AI
EXPLORATORY DATA ANALYSIS REPORT
========================================

DATASET OVERVIEW
Total transactions: {total}
Original columns: {df.shape[1] - 1}
Missing values: {missing_values.sum()}
Duplicate rows: {duplicates}
Duplicate percentage: {duplicate_percentage:.4f}%

CLASS DISTRIBUTION
Legitimate transactions: {legitimate}
Fraudulent transactions: {fraudulent}
Legitimate percentage: {legitimate_percentage:.4f}%
Fraud percentage: {fraud_percentage:.4f}%

TRANSACTION AMOUNT
Minimum amount: {df['Amount'].min():.2f}
Maximum amount: {df['Amount'].max():.2f}
Average amount: {df['Amount'].mean():.2f}
Median amount: {df['Amount'].median():.2f}

TIME ANALYSIS
Dataset duration: {df['Hour'].max():.2f} hours

TOP CORRELATED FEATURES
{top_correlations.to_string()}

NEXT STEPS
1. Investigate duplicate transactions.
2. Split data into training and evaluation sets.
3. Scale numerical features using training data.
4. Address class imbalance using training data only.
5. Train baseline machine learning models.
6. Evaluate precision, recall, F1 and PR-AUC.

========================================
"""

report_path = REPORTS_DIR / "eda_summary.txt"

report_path.write_text(summary, encoding="utf-8")


# ==========================================
# 20. Final Output
# ==========================================

print("\n" + "=" * 60)
print("EDA COMPLETED SUCCESSFULLY!")
print("=" * 60)

print("\nReports saved in:")
print(REPORTS_DIR)

print("\nVisualizations saved in:")
print(FIGURES_DIR)

print("\nTotal visualizations generated: 8")
print("\nNext Phase: Data Preprocessing")
