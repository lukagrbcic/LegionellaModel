"""
Random baseline evaluation matching the other exploratory scripts.

Uses the same data loading and split configuration as the model scripts,
but evaluates two random baselines:
  - Uniform Random: 50/50 coin flip
  - Stratified Random: Predicts positive class with probability equal to
    training set prevalence

Ship handling: Ship is EXCLUDED from features. No grouping by ship -
regular stratified splits are used (post-hoc analysis).

Output: metrics_baselines.json
"""

import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

# ==========================================
# 1. Load and Prepare Data
# ==========================================
csv_path = "../data_category.csv"
df = pd.read_csv(csv_path)

target = "Legionella"

all_to_drop = [
    "Legionella",
    "UBB37",
    "UBB22",
    "Be",
    "Al",
    "Ag",
    "Pb",
    "Ni",
    "Ship",
]

X = df.drop(columns=all_to_drop, errors="ignore").apply(pd.to_numeric, errors="coerce")

y_raw = pd.to_numeric(df[target], errors="coerce")
y = (y_raw > 0).astype(int)

# Combine X, y, and Ship for filtering
data = pd.concat([X, y.rename(target), df["Ship"]], axis=1).dropna()

# Filter out ships with fewer than MIN_SAMPLES_PER_SHIP samples
MIN_SAMPLES_PER_SHIP = 3
ship_counts = data["Ship"].value_counts()
valid_ships = ship_counts[ship_counts >= MIN_SAMPLES_PER_SHIP].index
data = data[data["Ship"].isin(valid_ships)].copy()

print(f"Filtered to ships with ≥{MIN_SAMPLES_PER_SHIP} samples: "
      f"{data['Ship'].nunique()} ships, {len(data)} samples")

X_clean = data[list(X.columns)].values
y_clean = data[target].values
feature_names = list(X.columns)

print(
    f"Clean dataset: {X_clean.shape[0]} samples, {X_clean.shape[1]} features "
    f"(ship EXCLUDED), {y_clean.sum()} positives "
    f"({100 * y_clean.mean():.1f}%)"
)

# ==========================================
# 2. Repeated Split Configuration
# ==========================================
N_SPLITS = 5
N_REPEATS = 10  # 50 total splits
EVAL_RANDOM_STATE = 42

def repeated_stratified_kfold(X, y, n_splits, n_repeats, random_state):
    """Emulates RepeatedStratifiedKFold by re-running with different random states."""
    for repeat in range(n_repeats):
        splitter = StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=random_state + repeat
        )
        for train_idx, test_idx in splitter.split(X, y):
            yield train_idx, test_idx

splits = list(repeated_stratified_kfold(
    X_clean, y_clean,
    n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=EVAL_RANDOM_STATE
))

# Metrics Accumulators
# Baseline A: Uniform Random (50/50 Coin Flip)
uniform_cm = np.zeros((2, 2), dtype=float)
uniform_precision = []
uniform_recall = []
uniform_f1 = []

# Baseline B: Stratified Random (Proportional to Class Imbalance)
stratified_cm = np.zeros((2, 2), dtype=float)
stratified_precision = []
stratified_recall = []
stratified_f1 = []

total_positives = 0

print(f"Evaluating Random Baselines across {len(splits)} splits (repeated StratifiedKFold, "
      f"n_splits={N_SPLITS}, n_repeats={N_REPEATS}, random_state={EVAL_RANDOM_STATE})...")
for train_idx, test_idx in splits:
    y_train, y_test = y_clean[train_idx], y_clean[test_idx]
    test_len = len(y_test)
    total_positives += y_test.sum()

    # --- Baseline A: Uniform Random Guessing (50% chance of 1, 50% chance of 0) ---
    y_pred_uniform = np.random.default_rng().choice([0, 1], size=test_len, p=[0.5, 0.5])

    uniform_cm += confusion_matrix(y_test, y_pred_uniform)
    uniform_precision.append(precision_score(y_test, y_pred_uniform, zero_division=0))
    uniform_recall.append(recall_score(y_test, y_pred_uniform, zero_division=0))
    uniform_f1.append(f1_score(y_test, y_pred_uniform, zero_division=0))

    # --- Baseline B: Stratified Random Guessing (Proportion matches training data) ---
    p_pos_train = y_train.mean()
    p_neg_train = 1.0 - p_pos_train

    y_pred_stratified = np.random.default_rng().choice([0, 1], size=test_len, p=[p_neg_train, p_pos_train])

    stratified_cm += confusion_matrix(y_test, y_pred_stratified)
    stratified_precision.append(precision_score(y_test, y_pred_stratified, zero_division=0))
    stratified_recall.append(recall_score(y_test, y_pred_stratified, zero_division=0))
    stratified_f1.append(f1_score(y_test, y_pred_stratified, zero_division=0))

# Average calculations
n_splits_actual = len(splits)
avg_positives = total_positives / n_splits_actual
uniform_cm_avg = uniform_cm / n_splits_actual
stratified_cm_avg = stratified_cm / n_splits_actual

# Calculate Mean and Std Dev parameters for Baseline A
u_prec_mean, u_prec_std = np.mean(uniform_precision), np.std(uniform_precision)
u_rec_mean, u_rec_std = np.mean(uniform_recall), np.std(uniform_recall)
u_f1_mean, u_f1_std = np.mean(uniform_f1), np.std(uniform_f1)

# Calculate Mean and Std Dev parameters for Baseline B
s_prec_mean, s_prec_std = np.mean(stratified_precision), np.std(stratified_precision)
s_rec_mean, s_rec_std = np.mean(stratified_recall), np.std(stratified_recall)
s_f1_mean, s_f1_std = np.mean(stratified_f1), np.std(stratified_f1)

# ==========================================
# 3. Print Results
# ==========================================
print("\n" + "="*50)
print("  RANDOM BASELINE EVALUATION RESULTS")
print("="*50)
print(f"Average Positives in Test Set: {avg_positives:.2f}\n")

print("--- BASELINE A: UNIFORM RANDOM (50/50 Coin Flip) ---")
print(f"Averaged Confusion Matrix:\n{uniform_cm_avg.round(2)}")
print(f"Precision: {u_prec_mean:.4f} ± {u_prec_std:.4f}")
print(f"Recall:    {u_rec_mean:.4f} ± {u_rec_std:.4f}")
print(f"F1-Score:  {u_f1_mean:.4f} ± {u_f1_std:.4f}\n")

print("--- BASELINE B: STRATIFIED RANDOM (Class-Proportional) ---")
print(f"Averaged Confusion Matrix:\n{stratified_cm_avg.round(2)}")
print(f"Precision: {s_prec_mean:.4f} ± {s_prec_std:.4f}")
print(f"Recall:    {s_rec_mean:.4f} ± {s_rec_std:.4f}")
print(f"F1-Score:  {s_f1_mean:.4f} ± {s_f1_std:.4f}")
print("="*50)

# ==========================================
# 4. Plot and Save Confusion Matrices Separately
# ==========================================
# --- Save Plot A: Uniform Random ---
plt.figure(figsize=(6, 5))
sns.heatmap(uniform_cm_avg, annot=True, fmt=".2f", cmap="Greens", cbar=False,
            annot_kws={"size": 12, "weight": "bold"})
plt.title(f"Uniform Random — Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.xticks([0.5, 1.5], ["0 (≤0)", "1 (>0)"])
plt.yticks([0.5, 1.5], ["0 (≤0)", "1 (>0)"], rotation=0)
plt.tight_layout()

plot_filename_u = "confusion_matrix_uniform_random.pdf"
plt.savefig(plot_filename_u, dpi=300, bbox_inches='tight')
print(f"\nSaved vector plot: {plot_filename_u}")
plt.close()

# --- Save Plot B: Stratified Random ---
plt.figure(figsize=(6, 5))
sns.heatmap(stratified_cm_avg, annot=True, fmt=".2f", cmap="Greens", cbar=False,
            annot_kws={"size": 12, "weight": "bold"})
plt.title(f"Stratified Random — Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.xticks([0.5, 1.5], ["0 (≤0)", "1 (>0)"])
plt.yticks([0.5, 1.5], ["0 (≤0)", "1 (>0)"], rotation=0)
plt.tight_layout()

plot_filename_s = "confusion_matrix_stratified_random.pdf"
plt.savefig(plot_filename_s, dpi=300, bbox_inches='tight')
print(f"Saved vector plot: {plot_filename_s}")
plt.close()

# ==========================================
# 5. JSON Conversion and Serialization
# ==========================================
baselines_export = {
    "uniform_random": {
        "target": str(target),
        "metrics": {
            "precision_mean": float(u_prec_mean),
            "precision_std": float(u_prec_std),
            "recall_mean": float(u_rec_mean),
            "recall_std": float(u_rec_std),
            "f1_score_mean": float(u_f1_mean),
            "f1_score_std": float(u_f1_std),
            "avg_test_positives": float(avg_positives)
        },
        "confusion_matrix": uniform_cm_avg.tolist()
    },
    "stratified_random": {
        "target": str(target),
        "metrics": {
            "precision_mean": float(s_prec_mean),
            "precision_std": float(s_prec_std),
            "recall_mean": float(s_rec_mean),
            "recall_std": float(s_rec_std),
            "f1_score_mean": float(s_f1_mean),
            "f1_score_std": float(s_f1_std),
            "avg_test_positives": float(avg_positives)
        },
        "confusion_matrix": stratified_cm_avg.tolist()
    }
}

json_filename = "metrics_baselines.json"
with open(json_filename, "w") as f:
    json.dump(baselines_export, f, indent=4)

print(f"Successfully compiled baseline metadata results into: {json_filename}")