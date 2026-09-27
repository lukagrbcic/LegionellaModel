"""
Script 2 of 2: Final model evaluation (CatBoost).

Fixes applied (matching the tuning script):
  1. Ship handling - a "Ship" column identifies which vessel each row came
     from, and the same ship appears multiple times (repeated/triplicate
     measurements). Every split below uses StratifiedGroupKFold so a given
     ship's rows always stay entirely on one side of train/test - never
     split across both. The ship name is mapped to an integer via a
     vocabulary loaded from ship_vocab.json (built once by the tuning
     script), so codes match exactly between tuning and evaluation. That
     integer column is passed to CatBoost via cat_features so it's treated
     as categorical, not as an ordered number - StandardScaler is applied
     to every other column but explicitly skips this one.
  2. Repeated group-safe evaluation instead of StratifiedShuffleSplit.
     StratifiedShuffleSplit has no group-aware equivalent for an arbitrary
     test_size, but test_size=0.25 is just "hold out 1 of 4 parts" - exactly
     what StratifiedGroupKFold(n_splits=4) gives you. Repeating that with
     different random seeds reproduces the "many evaluation splits" idea
     from the original script, but now with no ship ever leaking across
     train/test in any of them.

Consumes: best_params_catboost.json (see the note at the bottom of this
file about where that should come from now that tuning uses nested CV).
"""

import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from catboost import CatBoostClassifier

# ==============================================================================
# 1. SHIP VOCABULARY (must match the tuning script exactly - load, don't refit)
# ==============================================================================
SHIP_VOCAB_PATH = "ship_vocab.json"


def load_ship_vocab(path=SHIP_VOCAB_PATH):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"{path} not found. Run the tuning script first so the ship vocabulary "
            "is built once and shared - evaluation must not fit its own encoding."
        )


def encode_ships(series, vocab):
    # unseen ships -> -1 rather than crashing
    return series.map(vocab).fillna(-1).astype(int)


# ==============================================================================
# 2. LOAD AND PREPROCESS ENVIRONMENTAL DATA
# ==============================================================================
csv_path = "../data_fast.csv"  # <-- Update this path if your location changes
df = pd.read_csv(csv_path)

# Normalize column nomenclature if needed
if "UBB/22" not in df.columns and "UB/22" in df.columns:
    df.rename(columns={"UB/22": "UBB/22"}, inplace=True)

targets = ["Legionella", "UBB/37", "UBB/22"]
ship_col = "Ship"
all_to_drop = targets + ["Be", "Al", "Ag", "Pb", "Ni", ship_col]

# Isolate features (X) and explicitly typecast to numeric (Ship is handled separately)
X = df.drop(columns=all_to_drop, errors="ignore").apply(pd.to_numeric, errors="coerce")

ship_vocab = load_ship_vocab()

# Target under evaluation
active_targets = ['Legionella']

# ==============================================================================
# 3. LOAD TUNED HYPERPARAMETERS
# ==============================================================================
# With nested CV, tuning no longer produces one single "best" hyperparameter
# set (each outer fold can pick different params - that's expected). If you
# want a final set to deploy/evaluate here, run one more Optuna pass using the
# same procedure on the FULL dataset and save it to BEST_PARAMS_PATH below.
# Falling back to a hardcoded set if that file doesn't exist yet.
BEST_PARAMS_PATH = "best_params_catboost.json"
FALLBACK_PARAMS = {
    "iterations": 100,
    "learning_rate": 0.00125,
    "depth": 9,
    "l2_leaf_reg": 4.8248,
    "random_strength": 6.2272,
    "bagging_temperature": 0.71483,
}

try:
    with open(BEST_PARAMS_PATH) as f:
        best_params = json.load(f)["catboost"]["best_params"]
    print(f"Loaded tuned hyperparameters from {BEST_PARAMS_PATH}: {best_params}")
except FileNotFoundError:
    best_params = FALLBACK_PARAMS
    print(f"{BEST_PARAMS_PATH} not found - using fallback hardcoded hyperparameters: "
          f"{best_params}")

# ==============================================================================
# 4. EVALUATION PIPELINE AND REPEATED GROUP-SAFE SPLIT CONFIGURATION
# ==============================================================================
EVAL_N_SPLITS = 4            # 1/4 held out per split == test_size 0.25, group-safe
EVAL_N_REPEATS = 13          # 52 total splits (closest multiple of 4 to the original 50)
EVAL_RANDOM_STATE = 42

n_splits = EVAL_N_SPLITS * EVAL_N_REPEATS  # kept for the print statements below


def repeated_stratified_group_kfold(X, y, groups, n_splits, n_repeats, random_state):
    """
    Same helper as the tuning script: emulates a repeated stratified split
    but keeps every ship's rows entirely on one side of each split, across
    every repeat.
    """
    for repeat in range(n_repeats):
        splitter = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=random_state + repeat
        )
        for train_idx, test_idx in splitter.split(X, y, groups=groups):
            yield train_idx, test_idx


# Container to accumulate all data for later multi-classifier comparison
all_results_export = {}

for target in active_targets:
    print(f"\nProcessing target: {target}")

    # Process target variable into binary classes
    y_raw = pd.to_numeric(df[target], errors="coerce")
    y = (y_raw > 0).astype(int)

    # Drop rows containing NaNs globally across features, ship, and active target
    data = pd.concat([X, y.rename(target), df[ship_col]], axis=1).dropna()

    data["ship_code"] = encode_ships(data[ship_col], ship_vocab)

    feature_names = list(X.columns) + ["ship_code"]
    SHIP_COL_NAME = "ship_code"
    NUMERIC_COLS = list(X.columns)
    importance_accumulator = np.zeros(len(feature_names))

    # Keep X as a DataFrame (not .values): a plain numpy array gets forced to
    # a single float64 dtype once it passes through StandardScaler, silently
    # turning ship_code into a float - CatBoost then refuses cat_features
    # outright ("floating point ... means no categorical features"). A
    # DataFrame preserves per-column dtypes so ship_code can stay an int.
    X_clean = data[feature_names]
    y_clean = data[target].values
    groups_clean = data[ship_col].values

    def _cast_ship_col(frame, col=SHIP_COL_NAME):
        frame = frame.copy()
        frame[col] = frame[col].astype(int)
        return frame

    def make_preprocessor():
        column_transformer = ColumnTransformer(
            transformers=[
                ("scale", StandardScaler(), NUMERIC_COLS),
                ("ship", "passthrough", [SHIP_COL_NAME]),
            ],
            verbose_feature_names_out=False,
        ).set_output(transform="pandas")

        return Pipeline([
            ("column_transform", column_transformer),
            ("cast_ship", FunctionTransformer(_cast_ship_col)),
        ])

    # Compute inverse class frequencies dynamically to battle severe class imbalance
    num_negatives = np.sum(y_clean == 0)
    num_positives = np.sum(y_clean == 1)
    scale_pos_weight_value = num_negatives / max(1, num_positives)

    # Tracking containers for distribution statistics (Mean and Std Dev)
    precision_scores = []
    recall_scores = []
    f1_scores = []

    cm_total = np.zeros((2, 2), dtype=float)
    total_positives_test = 0
    actual_splits_run = 0

    print(f"Running {EVAL_N_REPEATS} repeats x {EVAL_N_SPLITS} group-safe folds "
          f"({n_splits} total evaluation splits)...")

    splits = repeated_stratified_group_kfold(
        X_clean, y_clean, groups_clean,
        n_splits=EVAL_N_SPLITS, n_repeats=EVAL_N_REPEATS, random_state=EVAL_RANDOM_STATE,
    )

    for train_idx, test_idx in splits:
        X_train, X_test = X_clean.iloc[train_idx], X_clean.iloc[test_idx]
        y_train, y_test = y_clean[train_idx], y_clean[test_idx]

        # Group-safety guardrail: fail loudly rather than silently leak
        train_ships = set(groups_clean[train_idx])
        test_ships = set(groups_clean[test_idx])
        assert train_ships.isdisjoint(test_ships), "a ship leaked across train/test!"

        # Define cross-validation safe data scaling and pipeline isolation
        model = Pipeline([
            ('preprocess', make_preprocessor()),
            ('catboost', CatBoostClassifier(
                **best_params,

                # --- Fixed Experimental Pipeline Controls ---
                loss_function='Logloss',
                eval_metric='F1',
                scale_pos_weight=scale_pos_weight_value,
                cat_features=[SHIP_COL_NAME],
                verbose=False,
                random_seed=42
            ))
        ])

        # Train model inside split scope
        model.fit(X_train, y_train)
        actual_splits_run += 1

        # Accumulate feature contribution importances out of the pipeline wrapper
        fitted_catboost = model.named_steps['catboost']
        importance_accumulator += fitted_catboost.get_feature_importance()

        # Generalization evaluations
        y_pred = model.predict(X_test)

        cm_total += confusion_matrix(y_test, y_pred)
        total_positives_test += y_test.sum()

        # Append scores to tracking arrays for variance metrics
        precision_scores.append(precision_score(y_test, y_pred, zero_division=0))
        recall_scores.append(recall_score(y_test, y_pred, zero_division=0))
        f1_scores.append(f1_score(y_test, y_pred, zero_division=0))

    # ==============================================================================
    # 5. STATISTICAL AGGREGATION & GRAPHICS GENERATION
    # ==============================================================================
    # Compute distribution parameters
    precision_avg, precision_std = np.mean(precision_scores), np.std(precision_scores)
    recall_avg, recall_std = np.mean(recall_scores), np.std(recall_scores)
    f1_avg, f1_std = np.mean(f1_scores), np.std(f1_scores)

    avg_importances = importance_accumulator / actual_splits_run
    cm_avg = cm_total / actual_splits_run
    avg_positives_test = total_positives_test / actual_splits_run

    # Print localized verification to standard output console
    print("\n" + "="*50)
    print(f" STATISTICAL EVALUATION SUMMARY: {target}")
    print("="*50)
    print(f"Evaluation splits run: {actual_splits_run}")
    print(f"Averaged Confusion Matrix:\n{cm_avg.round(2)}")
    print(f"Avg. Positives in Test Set Partition: {avg_positives_test:.2f}")
    print(f"Model Precision : {precision_avg:.4f} ± {precision_std:.4f}")
    print(f"Model Recall    : {recall_avg:.4f} ± {recall_std:.4f}")
    print(f"Model F1-Score  : {f1_avg:.4f} ± {f1_std:.4f}")

    # Render and save high-resolution publication matrix plot (.pdf vector standard)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm_avg, annot=True, fmt=".2f", cmap="Greens", cbar=False,
                annot_kws={"size": 12, "weight": "bold"})
    plt.title(f"CatBoost — Averaged Confusion Matrix ({actual_splits_run} Group-Safe Splits)")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.xticks([0.5, 1.5], ["0 (≤0)", "1 (>0)"])
    plt.yticks([0.5, 1.5], ["0 (≤0)", "1 (>0)"], rotation=0)
    plt.tight_layout()

    plot_filename = f"confusion_matrix_catboost_{target.lower()}.pdf"
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    print(f"Saved vector plot to document repository: {plot_filename}")
    plt.close()

    # Structure feature importances for serialization
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Average Importance (%)': avg_importances
    }).sort_values(by='Average Importance (%)', ascending=False).reset_index(drop=True)

    print("\n" + "-"*40)
    print("   STABILIZED FEATURE IMPORTANCES")
    print("-"*40)
    print(importance_df.to_string(index=False, float_format=lambda x: f"{x:.2f}%"))
    print("="*50 + "\n")

    # ==============================================================================
    # 6. JSON CONVERSION AND EXPORT SERIALIZATION
    # ==============================================================================
    # Clean and cast numpy arrays to native python primitives for structural JSON stability
    all_results_export["catboost"] = {
        "target": str(target),
        "eval_cv": {
            "scheme": "StratifiedGroupKFold (repeated, group=Ship)",
            "n_splits": EVAL_N_SPLITS,
            "n_repeats": EVAL_N_REPEATS,
            "random_state": EVAL_RANDOM_STATE,
            "actual_splits_run": actual_splits_run,
        },
        "metrics": {
            "precision_mean": float(precision_avg),
            "precision_std": float(precision_std),
            "recall_mean": float(recall_avg),
            "recall_std": float(recall_std),
            "f1_score_mean": float(f1_avg),
            "f1_score_std": float(f1_std),
            "avg_test_positives": float(avg_positives_test)
        },
        "confusion_matrix": cm_avg.tolist(),
        "feature_importances": dict(zip(importance_df['Feature'], importance_df['Average Importance (%)'].astype(float)))
    }

# Serialize compilation tracking instance to raw storage
json_filename = "metrics_catboost.json"
with open(json_filename, "w") as f:
    json.dump(all_results_export, f, indent=4)

print(f"Successfully compiled and structured metadata results into: {json_filename}")

# ==============================================================================
# NOTE on best_params provenance (see nested_cv_catboost.py's own note too):
# Nested CV gives you an honest *generalization estimate*, not a single
# deployable hyperparameter set - each outer fold can legitimately pick
# different params. If BEST_PARAMS_PATH above doesn't exist yet, generate it
# with one more Optuna search (same procedure, same search space) run once
# on the FULL dataset, and treat this script's reported metrics as your
# estimate of how that *procedure* generalizes - not a guarantee about this
# exact fitted model.
# ==============================================================================
