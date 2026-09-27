"""
Random baseline evaluation aligned exactly with the CatBoost outer CV.

There is no hyperparameter tuning for a random baseline, so the baseline
uses the SAME 10 outer test partitions produced by:
    StratifiedGroupKFold, 5 splits x 2 repeats, group=Ship.

This means the baseline respects the same ship-level independence as the
model evaluations.

Two baselines are reported:
  A. Uniform random: P(class 1) = 0.5
  B. Stratified random: P(class 1) = positive prevalence in OUTER TRAIN

The random generator is deterministic and reproducible.

Output: nested_cv_results_baselines.json
"""

import json

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

CSV_PATH = "../data_fast.csv"

OUTER_RANDOM_STATE = 99
OUTER_N_SPLITS = 5
OUTER_N_REPEATS = 2


# ==============================================================================
# DATA
# ==============================================================================
df = pd.read_csv(CSV_PATH)

if "UBB/22" not in df.columns and "UB/22" in df.columns:
    df.rename(columns={"UB/22": "UBB/22"}, inplace=True)

target = "Legionella"
ship_col = "Ship"

drop_cols = [
    "Legionella", "UBB/37", "UBB/22",
    "Be", "Al", "Ag", "Pb", "Ni"
]

X = df.drop(columns=drop_cols, errors="ignore").apply(
    pd.to_numeric,
    errors="coerce"
)

y_raw = pd.to_numeric(df[target], errors="coerce")
y = (y_raw > 0).astype(int)

data = pd.concat(
    [X, y.rename(target), df[ship_col]],
    axis=1
).dropna()

X_clean = data[X.columns]
y_clean = data[target].values
groups_clean = data[ship_col].values

print(
    f"Clean dataset: {len(X_clean)} samples, "
    f"{y_clean.sum()} positives ({100*y_clean.mean():.1f}%), "
    f"{len(set(groups_clean))} ships"
)


def repeated_sgkf(X, y, groups, n_splits, n_repeats, random_state):
    for repeat in range(n_repeats):
        splitter = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=random_state + repeat,
        )
        yield from splitter.split(X, y, groups)


# One deterministic RNG for the complete run.
rng = np.random.default_rng(OUTER_RANDOM_STATE)

uniform_results = []
stratified_results = []

uniform_cm_total = np.zeros((2, 2), dtype=float)
stratified_cm_total = np.zeros((2, 2), dtype=float)

outer_splits = repeated_sgkf(
    X_clean,
    y_clean,
    groups_clean,
    OUTER_N_SPLITS,
    OUTER_N_REPEATS,
    OUTER_RANDOM_STATE,
)

n_outer = OUTER_N_SPLITS * OUTER_N_REPEATS

for fold, (train_idx, test_idx) in enumerate(outer_splits, 1):

    y_train = y_clean[train_idx]
    y_test = y_clean[test_idx]

    train_ships = set(groups_clean[train_idx])
    test_ships = set(groups_clean[test_idx])

    assert train_ships.isdisjoint(test_ships)

    n_test = len(test_idx)

    # --------------------------------------------------------------------------
    # Uniform random baseline
    # --------------------------------------------------------------------------
    pred_uniform = rng.choice(
        [0, 1],
        size=n_test,
        p=[0.5, 0.5],
    )

    # --------------------------------------------------------------------------
    # Stratified random baseline
    # IMPORTANT: probability is derived from OUTER TRAIN only.
    # --------------------------------------------------------------------------
    p_pos = float(y_train.mean())

    pred_stratified = rng.choice(
        [0, 1],
        size=n_test,
        p=[1.0 - p_pos, p_pos],
    )

    uniform_cm = confusion_matrix(
        y_test, pred_uniform, labels=[0, 1]
    )
    stratified_cm = confusion_matrix(
        y_test, pred_stratified, labels=[0, 1]
    )

    uniform_cm_total += uniform_cm
    stratified_cm_total += stratified_cm

    uniform_results.append({
        "fold": fold,
        "precision": float(
            precision_score(y_test, pred_uniform, zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, pred_uniform, zero_division=0)
        ),
        "f1": float(
            f1_score(y_test, pred_uniform, zero_division=0)
        ),
    })

    stratified_results.append({
        "fold": fold,
        "train_positive_rate": p_pos,
        "precision": float(
            precision_score(
                y_test, pred_stratified, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_test, pred_stratified, zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                y_test, pred_stratified, zero_division=0
            )
        ),
    })

    print(
        f"Fold {fold}/{n_outer}: "
        f"uniform F1={uniform_results[-1]['f1']:.4f}, "
        f"stratified F1={stratified_results[-1]['f1']:.4f}"
    )


def aggregate(results):
    return {
        "precision_mean": float(
            np.mean([r["precision"] for r in results])
        ),
        "precision_std": float(
            np.std([r["precision"] for r in results])
        ),
        "recall_mean": float(
            np.mean([r["recall"] for r in results])
        ),
        "recall_std": float(
            np.std([r["recall"] for r in results])
        ),
        "f1_score_mean": float(
            np.mean([r["f1"] for r in results])
        ),
        "f1_score_std": float(
            np.std([r["f1"] for r in results])
        ),
    }


uniform_metrics = aggregate(uniform_results)
stratified_metrics = aggregate(stratified_results)

uniform_cm_avg = uniform_cm_total / n_outer
stratified_cm_avg = stratified_cm_total / n_outer

print("\n" + "=" * 60)
print("RANDOM BASELINES — GROUP-SAFE OUTER-CV EVALUATION")
print("=" * 60)

print("\nUNIFORM RANDOM")
print(f"Averaged confusion matrix:\n{uniform_cm_avg.round(2)}")
print(
    f"Precision: {uniform_metrics['precision_mean']:.4f} "
    f"+/- {uniform_metrics['precision_std']:.4f}"
)
print(
    f"Recall:    {uniform_metrics['recall_mean']:.4f} "
    f"+/- {uniform_metrics['recall_std']:.4f}"
)
print(
    f"F1:        {uniform_metrics['f1_score_mean']:.4f} "
    f"+/- {uniform_metrics['f1_score_std']:.4f}"
)

print("\nSTRATIFIED RANDOM")
print(f"Averaged confusion matrix:\n{stratified_cm_avg.round(2)}")
print(
    f"Precision: {stratified_metrics['precision_mean']:.4f} "
    f"+/- {stratified_metrics['precision_std']:.4f}"
)
print(
    f"Recall:    {stratified_metrics['recall_mean']:.4f} "
    f"+/- {stratified_metrics['recall_std']:.4f}"
)
print(
    f"F1:        {stratified_metrics['f1_score_mean']:.4f} "
    f"+/- {stratified_metrics['f1_score_std']:.4f}"
)


output = {
    "uniform_random": {
        "target": target,
        "stage": "nested_outer_cv_baseline",
        "outer_cv": {
            "scheme": "StratifiedGroupKFold (repeated, group=Ship)",
            "n_splits": OUTER_N_SPLITS,
            "n_repeats": OUTER_N_REPEATS,
            "random_state": OUTER_RANDOM_STATE,
        },
        "metrics": uniform_metrics,
        "confusion_matrix": uniform_cm_avg.tolist(),
        "per_fold_results": uniform_results,
    },
    "stratified_random": {
        "target": target,
        "stage": "nested_outer_cv_baseline",
        "outer_cv": {
            "scheme": "StratifiedGroupKFold (repeated, group=Ship)",
            "n_splits": OUTER_N_SPLITS,
            "n_repeats": OUTER_N_REPEATS,
            "random_state": OUTER_RANDOM_STATE,
        },
        "stratified_probability_source": "outer_train",
        "metrics": stratified_metrics,
        "confusion_matrix": stratified_cm_avg.tolist(),
        "per_fold_results": stratified_results,
    },
}

with open("nested_cv_results_baselines.json", "w") as f:
    json.dump(output, f, indent=4)

print("\nSaved: nested_cv_results_baselines.json")
