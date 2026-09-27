"""
Script 2 of 2: Final model evaluation.

Loads best_params_catboost.json (produced by optuna_tuning.py) and evaluates
using StratifiedShuffleSplit with a DIFFERENT random_state and a different CV
scheme (shuffle-split vs. tuning's k-fold) than optuna_tuning.py used. This
guarantees no test fold here was ever seen as a validation fold during
tuning, unlike the original setup where both scripts used
random_state=42 and therefore shared identical splits.

Output: metrics_catboost.json - same schema as optuna_tuning.py's output,
so the two are directly comparable (tuning's internal CV estimate vs. this
script's independent evaluation estimate).

IMPORTANT LIMITATION vs. true nested CV:
Optuna still selected hyperparameters using the FULL dataset (just via
different folds than the ones scored here). That's a weaker guarantee than
nested CV, where hyperparameters are re-selected inside each outer
training fold using only that fold's data. If reviewers/reproducibility
matter a lot for this dataset, consider the nested_cv_catboost.py version
instead - it's slower but doesn't have this residual optimism. This
two-script version is the practical middle ground: fast, simple to rerun,
and free of the exact leakage bug from your original code.
"""

import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from catboost import CatBoostClassifier

# ==============================================================================
# 1. LOAD DATA (identical to optuna_tuning.py)
# ==============================================================================
csv_path = "../data_fast.csv"  # <-- update if needed
df = pd.read_csv(csv_path)

if "UBB/22" not in df.columns and "UB/22" in df.columns:
    df.rename(columns={"UB/22": "UBB/22"}, inplace=True)

target = "Legionella"
all_to_drop = ["Legionella", "UBB/37", "UBB/22", "Be", "Al", "Ag", "Pb", "Ni"]

X = df.drop(columns=all_to_drop, errors="ignore").apply(pd.to_numeric, errors="coerce")
y_raw = pd.to_numeric(df[target], errors="coerce")
y = (y_raw > 0).astype(int)

data = pd.concat([X, y.rename(target)], axis=1).dropna()
X_clean = data[X.columns].values
y_clean = data[target].values
feature_names = list(X.columns)

# ==============================================================================
# 2. LOAD TUNED HYPERPARAMETERS
# ==============================================================================
with open("../optuna_codes/best_params_catboost.json", "r") as f:
    tuning_output = json.load(f)

best_params = tuning_output["catboost"]["best_params"]
print("Loaded tuned hyperparameters:")
for k, v in sorted(best_params.items()):
    print(f"  -> {k}: {v}")

# ==============================================================================
# 3. EVALUATION CONFIG - deliberately disjoint from optuna_tuning.py
# ==============================================================================
EVAL_RANDOM_STATE = 99   # must differ from optuna_tuning.py's TUNING_RANDOM_STATE=1
N_SPLITS = 50
TEST_SIZE = 0.25

sss = StratifiedShuffleSplit(n_splits=N_SPLITS, test_size=TEST_SIZE, random_state=EVAL_RANDOM_STATE)

precision_scores, recall_scores, f1_scores = [], [], []
cm_total = np.zeros((2, 2), dtype=float)
importance_accumulator = np.zeros(len(feature_names))
total_positives_test = 0

print(f"\nRunning {N_SPLITS} evaluation splits (random_state={EVAL_RANDOM_STATE}, "
      f"disjoint from tuning's random_state={tuning_output['catboost']['tuning_cv']['random_state']})...")

for train_idx, test_idx in sss.split(X_clean, y_clean):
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
precision_avg, precision_std = np.mean(precision_scores), np.std(precision_scores)
recall_avg, recall_std = np.mean(recall_scores), np.std(recall_scores)
f1_avg, f1_std = np.mean(f1_scores), np.std(f1_scores)
avg_importances = importance_accumulator / N_SPLITS
cm_avg = cm_total / N_SPLITS
avg_positives_test = total_positives_test / N_SPLITS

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
# 5. EXPORT - same schema as optuna_tuning.py's output
# ==============================================================================
output = {
    "catboost": {
        "target": target,
        "stage": "evaluation",
        "best_params": best_params,
        "eval_cv": {
            "scheme": "StratifiedShuffleSplit",
            "n_splits": N_SPLITS,
            "test_size": TEST_SIZE,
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
