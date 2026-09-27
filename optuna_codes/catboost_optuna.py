"""
True nested cross-validation for CatBoost hyperparameter tuning + evaluation.

This replaces the two-script (tune-then-evaluate) workflow with a single
script that does proper nested CV:

  - OUTER loop: splits the full dataset into outer-train / outer-test folds.
    The outer-test fold is NEVER touched during hyperparameter search for
    that fold - it's used only, at the very end, to compute one reported
    score for that fold.
  - INNER loop: runs *inside* each outer-train fold. Optuna searches for the
    best hyperparameters using only inner CV over the outer-train data -
    the outer-test rows are structurally unreachable from here.
  - The winning hyperparameters (per outer fold) are refit on the FULL
    outer-train fold, then scored once on the untouched outer-test fold.

Outer-test scores are then averaged for a much more honest generalization
estimate than the tune-then-evaluate two-script approach: no row ever
influences both the hyperparameter choice and the score computed on it
within the same fold.

IMPORTANT - what this does and doesn't give you:
  - It gives you an estimate of how well "the tuning procedure" (Optuna +
    this search space + this inner CV) generalizes, averaged over folds.
  - It does NOT hand you a single final hyperparameter set to ship, because
    each outer fold may pick different hyperparameters (that's expected and
    correct - it's part of the point of nested CV). If you need one final
    model to deploy, run a separate, final Optuna search using the SAME
    procedure on the FULL dataset, and report the nested-CV score above as
    your generalization estimate for "a model tuned this way", not as the
    score of that specific final model.

Ship handling (group-safe):
  A "Ship" column identifies which vessel each row came from, and the same
  ship appears multiple times (repeated/triplicate measurements). Splitting
  a ship's rows across train and test would let the model partly recognize
  the ship rather than generalize, so every split below uses
  StratifiedGroupKFold: it keeps each ship's rows entirely on one side of
  every fold, while still trying to balance the target class across folds
  as well as group constraints allow. There's no built-in "repeated" group
  splitter in sklearn, so repeats are emulated by re-instantiating the
  splitter with a different random_state each time.

  The ship name itself is mapped to an integer via a vocabulary dict that's
  built once and saved to ship_vocab.json, so tuning and evaluation always
  use the same codes. That integer column is passed to CatBoost via
  cat_features so it's treated as categorical, not as an ordered number.

Cost warning: nested CV multiplies runtime substantially. Outer folds x
Optuna trials x inner folds = total CatBoost fits. With the defaults below:
  5 outer splits x 2 repeats = 10 outer folds
  100 trials/outer fold
  3 inner splits x 3 repeats = 9 inner folds per trial
  => 10 * 100 * 9 = 9,000 CatBoost fits total.
Turn N_TRIALS / inner splits / outer repeats down further if this is too
slow for your machine; turn them up if you have compute to spare and want
a less noisy estimate.
"""

import json
import logging
import warnings

import numpy as np
import pandas as pd
import optuna
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.metrics import f1_score
from catboost import CatBoostClassifier

logging.getLogger("catboost").setLevel(logging.ERROR)
optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

# ==============================================================================
# 1. SHIP VOCABULARY (build once, reuse everywhere)
# ==============================================================================
SHIP_VOCAB_PATH = "ship_vocab.json"


def build_ship_vocab(df, column="Ship", path=SHIP_VOCAB_PATH):
    """Fit the vocabulary once and persist it so every script uses identical codes."""
    ships_sorted = sorted(df[column].dropna().unique())
    vocab = {ship: i for i, ship in enumerate(ships_sorted)}
    with open(path, "w") as f:
        json.dump(vocab, f, indent=2, ensure_ascii=False)
    return vocab


def load_or_build_ship_vocab(df, column="Ship", path=SHIP_VOCAB_PATH):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return build_ship_vocab(df, column=column, path=path)


def encode_ships(series, vocab):
    # unseen ships (e.g. at future inference time) -> -1 rather than crashing
    return series.map(vocab).fillna(-1).astype(int)


# ==============================================================================
# 2. LOAD DATA
# ==============================================================================
csv_path = "../data_category.csv"  # <-- update if needed
df = pd.read_csv(csv_path)

if "UBB/22" not in df.columns and "UB/22" in df.columns:
    df.rename(columns={"UB/22": "UBB/22"}, inplace=True)

target = "Legionella"
ship_col = "Ship"
all_to_drop = ["Legionella", "UBB/37", "UBB/22", "Be", "Al", "Ag", "Pb", "Ni", "Ship"]

X = df.drop(columns=all_to_drop, errors="ignore").apply(pd.to_numeric, errors="coerce")
y_raw = pd.to_numeric(df[target], errors="coerce")
y = (y_raw > 0).astype(int)

data = pd.concat([X, y.rename(target), df[ship_col]], axis=1).dropna()

ship_vocab = load_or_build_ship_vocab(data, column=ship_col)
data["ship_code"] = encode_ships(data[ship_col], ship_vocab)

feature_names = list(X.columns) + ["ship_code"]
SHIP_COL_NAME = "ship_code"
NUMERIC_COLS = list(X.columns)  # everything except ship_code gets scaled

# Keep X as a DataFrame (not .values) - this matters. CatBoost's cat_features
# check inspects the array dtype: a plain numpy array is forced to a single
# dtype (float64) once it passes through StandardScaler, so ship_code would
# silently become a float and CatBoost would refuse cat_features entirely.
# A DataFrame preserves per-column dtypes instead.
X_clean = data[feature_names]
y_clean = data[target].values
groups_clean = data[ship_col].values  # raw ship name used as the group key for splitting

print(f"Clean dataset: {X_clean.shape[0]} samples, {X_clean.shape[1]} features "
      f"(including ship_code), {y_clean.sum()} positives ({100 * y_clean.mean():.1f}%), "
      f"{len(set(groups_clean))} distinct ships")


def _cast_ship_col(frame, col=SHIP_COL_NAME):
    """ColumnTransformer's pandas output still needs this: passthrough columns
    can get upcast to float to match the scaled columns' dtype. Cast back to
    int explicitly so CatBoost sees a genuine non-float column."""
    frame = frame.copy()
    frame[col] = frame[col].astype(int)
    return frame


def make_preprocessor():
    """Fresh instance per fold: StandardScaler has fit state.
    ship_code is passed through untouched (no scaling) and cast back to int
    so CatBoost treats it as categorical via cat_features, not as an ordered
    number."""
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


# ==============================================================================
# 3. NESTED CV CONFIG
# ==============================================================================
OUTER_RANDOM_STATE = 99
OUTER_N_SPLITS = 5
OUTER_N_REPEATS = 2          # 10 outer folds total

INNER_RANDOM_STATE = 1
INNER_N_SPLITS = 3
INNER_N_REPEATS = 3          # 9 inner folds per Optuna trial

N_TRIALS = 100               # per outer fold - reduce if this is too slow


def repeated_stratified_group_kfold(X, y, groups, n_splits, n_repeats, random_state):
    """
    Emulates RepeatedStratifiedKFold but with group-safety: every ship's
    rows stay entirely in either the train or the test side of each split,
    across every repeat. sklearn has no built-in repeated version of
    StratifiedGroupKFold, so this just re-runs the splitter with a fresh
    random_state per repeat.
    """
    for repeat in range(n_repeats):
        splitter = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=random_state + repeat
        )
        for train_idx, test_idx in splitter.split(X, y, groups=groups):
            yield train_idx, test_idx


def make_inner_objective(X_outer_train, y_outer_train, groups_outer_train):
    """
    Builds an Optuna objective that can only ever see the outer-train fold
    passed in here. The outer-test rows (and their ships) for this fold are
    never in scope - they aren't even passed into this function.
    """

    def objective(trial):
        params = {
            "iterations": trial.suggest_int("iterations", 100, 600, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
            "depth": trial.suggest_int("depth", 4, 8),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-1, 10.0, log=True),
            "random_strength": trial.suggest_float("random_strength", 1e-9, 10.0, log=True),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
        }

        scores = []
        inner_splits = repeated_stratified_group_kfold(
            X_outer_train, y_outer_train, groups_outer_train,
            n_splits=INNER_N_SPLITS, n_repeats=INNER_N_REPEATS,
            random_state=INNER_RANDOM_STATE,
        )
        for tr_idx, val_idx in inner_splits:
            X_tr, X_val = X_outer_train.iloc[tr_idx], X_outer_train.iloc[val_idx]
            y_tr, y_val = y_outer_train[tr_idx], y_outer_train[val_idx]

            n_neg, n_pos = np.sum(y_tr == 0), np.sum(y_tr == 1)
            spw = n_neg / max(1, n_pos)

            model = Pipeline([
                ("preprocess", make_preprocessor()),
                ("catboost", CatBoostClassifier(
                    **params,
                    loss_function="Logloss",
                    eval_metric="F1",
                    scale_pos_weight=spw,
                    cat_features=[SHIP_COL_NAME],
                    verbose=False,
                    random_seed=42,
                )),
            ])
            model.fit(X_tr, y_tr)
            y_pred = model.predict(X_val)
            scores.append(f1_score(y_val, y_pred, zero_division=0))

        return float(np.mean(scores))

    return objective


# ==============================================================================
# 3. RUN NESTED CV
# ==============================================================================
if __name__ == "__main__":
    outer_results = []
    n_outer_folds = OUTER_N_SPLITS * OUTER_N_REPEATS

    outer_splits = repeated_stratified_group_kfold(
        X_clean, y_clean, groups_clean,
        n_splits=OUTER_N_SPLITS, n_repeats=OUTER_N_REPEATS,
        random_state=OUTER_RANDOM_STATE,
    )

    for fold_idx, (outer_train_idx, outer_test_idx) in enumerate(outer_splits, start=1):
        X_outer_train, X_outer_test = X_clean.iloc[outer_train_idx], X_clean.iloc[outer_test_idx]
        y_outer_train, y_outer_test = y_clean[outer_train_idx], y_clean[outer_test_idx]
        groups_outer_train = groups_clean[outer_train_idx]

        train_ships = set(groups_clean[outer_train_idx])
        test_ships = set(groups_clean[outer_test_idx])
        assert train_ships.isdisjoint(test_ships), "a ship leaked across train/test!"

        print(f"\n=== Outer fold {fold_idx}/{n_outer_folds} "
              f"(train={len(outer_train_idx)} rows/{len(train_ships)} ships, "
              f"test={len(outer_test_idx)} rows/{len(test_ships)} ships) ===")

        # --- Inner tuning: sees ONLY outer_train, never outer_test ---
        objective = make_inner_objective(X_outer_train, y_outer_train, groups_outer_train)
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)

        best_params = study.best_params
        print(f"  Best inner CV F1: {study.best_value:.4f}  params: {best_params}")

        # --- Refit winning params on the FULL outer-train fold ---
        n_neg, n_pos = np.sum(y_outer_train == 0), np.sum(y_outer_train == 1)
        spw = n_neg / max(1, n_pos)

        final_model = Pipeline([
            ("preprocess", make_preprocessor()),
            ("catboost", CatBoostClassifier(
                **best_params,
                loss_function="Logloss",
                eval_metric="F1",
                scale_pos_weight=spw,
                cat_features=[SHIP_COL_NAME],
                verbose=False,
                random_seed=42,
            )),
        ])
        final_model.fit(X_outer_train, y_outer_train)

        # --- Score EXACTLY ONCE on the untouched outer-test fold ---
        y_pred = final_model.predict(X_outer_test)
        test_f1 = f1_score(y_outer_test, y_pred, zero_division=0)
        print(f"  Outer-test F1 (unbiased for this fold): {test_f1:.4f}")

        outer_results.append({
            "fold": fold_idx,
            "best_params": best_params,
            "inner_cv_f1": float(study.best_value),
            "outer_test_f1": float(test_f1),
            "n_train": int(len(outer_train_idx)),
            "n_test": int(len(outer_test_idx)),
        })

    # ==========================================================================
    # 4. SUMMARIZE
    # ==========================================================================
    test_scores = [r["outer_test_f1"] for r in outer_results]

    print("\n" + "=" * 50)
    print("  NESTED CV COMPLETE")
    print("=" * 50)
    print(f"Outer-test F1 per fold: {[f'{s:.3f}' for s in test_scores]}")
    print(f"Mean outer-test F1: {np.mean(test_scores):.4f}  (+/- {np.std(test_scores):.4f})")
    print("\nNote: hyperparameters differed across outer folds (this is expected).")
    print("This mean/std is your generalization estimate for the TUNING PROCEDURE,")
    print("not the score of any single fixed hyperparameter set.")

    output = {
        "catboost": {
            "target": target,
            "stage": "nested_cv",
            "outer_cv": {
                "scheme": "StratifiedGroupKFold (repeated, group=Ship)",
                "n_splits": OUTER_N_SPLITS,
                "n_repeats": OUTER_N_REPEATS,
                "random_state": OUTER_RANDOM_STATE,
            },
            "inner_cv": {
                "scheme": "StratifiedGroupKFold (repeated, group=Ship)",
                "n_splits": INNER_N_SPLITS,
                "n_repeats": INNER_N_REPEATS,
                "random_state": INNER_RANDOM_STATE,
            },
            "ship_vocab_path": SHIP_VOCAB_PATH,
            "per_fold_results": outer_results,
            "metrics": {
                "f1_score_mean": float(np.mean(test_scores)),
                "f1_score_std": float(np.std(test_scores)),
            },
        }
    }

    with open("nested_cv_results_catboost.json", "w") as f:
        json.dump(output, f, indent=4)

    print("\nSaved: nested_cv_results_catboost.json")
