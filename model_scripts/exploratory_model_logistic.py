"""
Logistic Regression evaluation using nested CV hyperparameters.

Loads hyperparameters from nested_cv_results_logreg.json (produced by
logistic_reg_optuna.py) and evaluates using StratifiedShuffleSplit.

Ship handling: Ship is EXCLUDED from features (used only for grouping in
the nested CV). This prevents leakage where ships in test folds never
appear in training.

Output: metrics_lr.json
"""

import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

# ==============================================================================
# 1. LOAD AND PREPROCESS ENVIRONMENTAL DATA (matches optuna_codes/logistic_reg_optuna.py)
# ==============================================================================
csv_path = "../data_category.csv"
df = pd.read_csv(csv_path)

if "UBB/22" not in df.columns and "UB/22" in df.columns:
    df.rename(columns={"UB/22": "UBB/22"}, inplace=True)

target = "Legionella"
ship_col = "Ship"

all_to_drop = [
    "Legionella",
    "UBB/37",
    "UBB/22",
    "Be",
    "Al",
    "Ag",
    "Pb",
    "Ni",
    "Ship",
]

# Isolate features (X) and explicitly typecast to numeric
X = df.drop(columns=all_to_drop, errors="ignore").apply(
    pd.to_numeric, errors="coerce"
)

# Process target variable into binary classes
y_raw = pd.to_numeric(df[target], errors="coerce")
y = (y_raw > 0).astype(int)

# Drop rows containing NaNs globally across features and active target
data = pd.concat([X, y, df[ship_col]], axis=1).dropna()
X_clean = data[list(X.columns)].values
y_clean = data[target].values
groups_clean = data[ship_col].values
feature_names = list(X.columns)

print(
    f"Clean dataset: {X_clean.shape[0]} samples, {X_clean.shape[1]} features "
    f"(ship EXCLUDED from features), {y_clean.sum()} positives "
    f"({100 * y_clean.mean():.1f}%), "
    f"{len(set(groups_clean))} distinct ships"
)

# ==============================================================================
# 2. LOAD HYPERPARAMETERS FROM NESTED CV RESULTS
# ==============================================================================
with open("../optuna_codes/nested_cv_results_logreg.json", "r") as f:
    nested_results = json.load(f)

# Use first fold's best params (each fold has different params in nested CV)
best_params = nested_results["logreg"]["per_fold_results"][0]["best_params"]
print("Loaded hyperparameters from nested CV (fold 1):")
for k, v in sorted(best_params.items()):
    print(f"  -> {k}: {v}")

# ==============================================================================
# 3. EVALUATION PIPELINE AND REPEATED SPLIT CONFIGURATION
# ==============================================================================
n_splits = 50
test_size = 0.25

# Container to accumulate all data for later multi-classifier comparison
all_results_export = {}

# Tracking containers for distribution statistics (Mean and Std Dev)
precision_scores = []
recall_scores = []
f1_scores = []

cm_total = np.zeros((2, 2), dtype=float)
total_positives_test = 0

# Set up reproducible stratified splits
sss = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=42)

print(f"Running {n_splits} evaluation splits...")
for train_idx, test_idx in sss.split(X_clean, y_clean):
    X_train, X_test = X_clean[train_idx], X_clean[test_idx]
    y_train, y_test = y_clean[train_idx], y_clean[test_idx]

    # Define cross-validation safe data scaling and pipeline isolation
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('lr', LogisticRegression(
            # --- Nested CV Tuned Hyperparameters ---
            **best_params,

            # --- Pipeline Controls ---
            class_weight='balanced',
            max_iter=1000,
            random_state=42
        ))
    ])

    # Train model inside split scope
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Accumulate absolute validation components
    cm_total += confusion_matrix(y_test, y_pred)
    total_positives_test += y_test.sum()

    # Append validation scores to tracking arrays for variance metrics
    precision_scores.append(precision_score(y_test, y_pred, zero_division=0))
    recall_scores.append(recall_score(y_test, y_pred, zero_division=0))
    f1_scores.append(f1_score(y_test, y_pred, zero_division=0))

# ==============================================================================
# 4. STATISTICAL AGGREGATION & GRAPHICS GENERATION
# ==============================================================================
# Compute Model distribution parameters
precision_avg, precision_std = np.mean(precision_scores), np.std(precision_scores)
recall_avg, recall_std = np.mean(recall_scores), np.std(recall_scores)
f1_avg, f1_std = np.mean(f1_scores), np.std(f1_scores)

cm_avg = cm_total / n_splits
avg_positives_test = total_positives_test / n_splits

# Print clean verification overview to console
print("\n" + "="*50)
print(f" STATISTICAL EVALUATION SUMMARY: Logistic Regression ({target})")
print("="*50)
print(f"Averaged Confusion Matrix:\n{cm_avg.round(2)}")
print(f"Avg. Positives in Test Set Partition: {avg_positives_test:.2f}")
print(f"Model Precision   : {precision_avg:.4f} ± {precision_std:.4f}")
print(f"Model Recall      : {recall_avg:.4f} ± {recall_std:.4f}")
print(f"Model F1-Score    : {f1_avg:.4f} ± {f1_std:.4f}")
print("-" * 50)

# Render and save high-resolution publication matrix plot (.pdf vector standard)
plt.figure(figsize=(6, 5))
sns.heatmap(cm_avg, annot=True, fmt=".2f", cmap="Greens", cbar=False,
            annot_kws={"size": 12, "weight": "bold"})
plt.title(f"LogisticRegression — Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.xticks([0.5, 1.5], ["0 (≤0)", "1 (>0)"])
plt.yticks([0.5, 1.5], ["0 (≤0)", "1 (>0)"], rotation=0)
plt.tight_layout()

plot_filename = f"confusion_matrix_lr_{target.lower()}.pdf"
plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
print(f"Saved vector plot to document repository: {plot_filename}")
plt.close()

# ==============================================================================
# 5. JSON CONVERSION AND EXPORT SERIALIZATION
# ==============================================================================
# Clean and cast numpy configurations into standard Python JSON-friendly objects
all_results_export["logistic_regression"] = {
    "target": str(target),
    "best_params": best_params,
    "metrics": {
        "precision_mean": float(precision_avg),
        "precision_std": float(precision_std),
        "recall_mean": float(recall_avg),
        "recall_std": float(recall_std),
        "f1_score_mean": float(f1_avg),
        "f1_score_std": float(f1_std),
        "avg_test_positives": float(avg_positives_test)
    },
    "confusion_matrix": cm_avg.tolist()
}

# Serialize compilation tracking instance to raw storage
json_filename = "metrics_lr.json"
with open(json_filename, "w") as f:
    json.dump(all_results_export, f, indent=4)

print(f"Successfully compiled and structured metadata results into: {json_filename}")