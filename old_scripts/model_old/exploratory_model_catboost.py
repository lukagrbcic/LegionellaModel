"""
Script 2 of 2: Final model evaluation using nested CV hyperparameters.

Loads hyperparameters from nested_cv_results_catboost.json (produced by
catboost_optuna.py) and evaluates using repeated StratifiedKFold.

Ship handling: Ship is EXCLUDED from features. No grouping by ship -
regular stratified splits are used (post-hoc analysis).

Output: metrics_catboost.json
"""

import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from catboost import CatBoostClassifier

# ==============================================================================
# 1. LOAD DATA
# ==============================================================================
csv_path = "../data_category.csv"
df = pd.read_csv(csv_path)

target = "Legionella"
all_to_drop = ["Legionella", "UBB37", "UBB22", "Be", "Al", "Ag", "Pb", "Ni", "Ship"]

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

print(f"Clean dataset: {X_clean.shape[0]} samples, {X_clean.shape[1]} features "
      f"(ship EXCLUDED), {y_clean.sum()} positives "
      f"({100 * y_clean.mean():.1f}%)")

# ==============================================================================
# 2. LOAD HYPERPARAMETERS FROM NESTED CV RESULTS
# ==============================================================================
with open("../optuna_codes/nested_cv_results_catboost.json", "r") as f:
    nested_results = json.load(f)

# Use first fold's best params
best_params = nested_results["catboost"]["per_fold_results"][0]["best_params"]
print("Loaded hyperparameters from nested CV (fold 1):")
for k, v in sorted(best_params.items()):
    print(f"  -> {k}: {v}")

# ==============================================================================
# 3. EVALUATION CONFIG - Repeated StratifiedKFold
# ==============================================================================
EVAL_RANDOM_STATE = 99
N_SPLITS = 5
N_REPEATS = 10  # 50 total splits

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

precision_scores, recall_scores, f1_scores = [], [], []
cm_total = np.zeros((2, 2), dtype=float)
importance_accumulator = np.zeros(len(feature_names))
total_positives_test = 0

print(f"\nRunning {len(splits)} evaluation splits (repeated StratifiedKFold, "
      f"n_splits={N_SPLITS}, n_repeats={N_REPEATS}, random_state={EVAL_RANDOM_STATE})...")

for train_idx, test_idx in splits:
    X_train, X_test = X_clean[train_idx], X_clean[test_idx]
    y_train, y_test = y_clean[train_idx], y_clean[test_idx]

    n_neg, n_pos = np.sum(y_train == 0), np.sum(y_train == 1)
    spw = n_neg / max(1, n_pos)

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("catboost", CatBoostClassifier(
            **best_params,
            loss_function="Logloss",
            eval_metric="F1",
            scale_pos_weight=spw,
            verbose=False,
            random_seed=42,
        )),
    ])
    model.fit(X_train, y_train)

    importance_accumulator += model.named_steps["catboost"].get_feature_importance()

    y_pred = model.predict(X_test)
    cm_total += confusion_matrix(y_test, y_pred, labels=[0, 1])
    total_positives_test += y_test.sum()

    precision_scores.append(precision_score(y_test, y_pred, zero_division=0))
    recall_scores.append(recall_score(y_test, y_pred, zero_division=0))
    f1_scores.append(f1_score(y_test, y_pred, zero_division=0))

# ==============================================================================
# 4. AGGREGATE + REPORT
# ==============================================================================
n_splits_actual = len(splits)
precision_avg, precision_std = np.mean(precision_scores), np.std(precision_scores)
recall_avg, recall_std = np.mean(recall_scores), np.std(recall_scores)
f1_avg, f1_std = np.mean(f1_scores), np.std(f1_scores)
avg_importances = importance_accumulator / n_splits_actual
cm_avg = cm_total / n_splits_actual
avg_positives_test = total_positives_test / n_splits_actual

print("\n" + "=" * 50)
print(f" STATISTICAL EVALUATION SUMMARY: {target}")
print("=" * 50)
print(f"Averaged Confusion Matrix:\n{cm_avg.round(2)}")
print(f"Avg. Positives in Test Set Partition: {avg_positives_test:.2f}")
print(f"Model Precision : {precision_avg:.4f} ± {precision_std:.4f}")
print(f"Model Recall    : {recall_avg:.4f} ± {recall_std:.4f}")
print(f"Model F1-Score  : {f1_avg:.4f} ± {f1_std:.4f}")

plt.figure(figsize=(6, 5))
sns.heatmap(cm_avg, annot=True, fmt=".2f", cmap="Greens", cbar=False,
            annot_kws={"size": 12, "weight": "bold"})
plt.title("CatBoost — Averaged Confusion Matrix (50 Splits)")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.xticks([0.5, 1.5], ["0 (≤0)", "1 (>0)"])
plt.yticks([0.5, 1.5], ["0 (≤0)", "1 (>0)"], rotation=0)
plt.tight_layout()
plot_filename = f"confusion_matrix_catboost_{target.lower()}.pdf"
plt.savefig(plot_filename, dpi=300, bbox_inches="tight")
print(f"Saved vector plot to: {plot_filename}")
plt.close()

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Average Importance (%)": avg_importances,
}).sort_values(by="Average Importance (%)", ascending=False).reset_index(drop=True)
print("\nStabilized feature importances:")
print(importance_df.to_string(index=False, float_format=lambda x: f"{x:.2f}%"))

# ==============================================================================
# 5. EXPORT
# ==============================================================================
output = {
    "catboost": {
        "target": target,
        "stage": "evaluation",
        "best_params": best_params,
        "eval_cv": {
            "scheme": "Repeated StratifiedKFold",
            "n_splits": N_SPLITS,
            "n_repeats": N_REPEATS,
            "random_state": EVAL_RANDOM_STATE,
        },
        "metrics": {
            "precision_mean": float(precision_avg),
            "precision_std": float(precision_std),
            "recall_mean": float(recall_avg),
            "recall_std": float(recall_std),
            "f1_score_mean": float(f1_avg),
            "f1_score_std": float(f1_std),
            "avg_test_positives": float(avg_positives_test),
        },
        "confusion_matrix": cm_avg.tolist(),
        "feature_importances": dict(zip(importance_df["Feature"],
                                         importance_df["Average Importance (%)"].astype(float))),
    }
}

with open("metrics_catboost.json", "w") as f:
    json.dump(output, f, indent=4)

print("\nSaved: metrics_catboost.json")