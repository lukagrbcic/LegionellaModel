"""
True nested cross-validation for Logistic Regression hyperparameter tuning + evaluation.

This follows the same nested-CV procedure as the CatBoost script:
  - OUTER loop: 5 folds x 2 repeats.
  - INNER loop: 3 folds x 3 repeats inside each outer-train fold.
  - Optuna searches only on the outer-train data.
  - The winning parameters are refit on the full outer-train fold.
  - The untouched outer-test fold is scored exactly once.

Ship handling:
  - Ship is the grouping variable and is never split across train/test.
  - A shared ship vocabulary is persisted in ship_vocab.json.
  - For Logistic Regression, ship_code is one-hot encoded so Ship is treated
    as categorical rather than as an ordered numeric variable.

Output: nested_cv_results_logreg.json
"""

import json
import logging
import warnings

import numpy as np
import pandas as pd
import optuna
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")
logging.getLogger("optuna").setLevel(logging.WARNING)

# ==============================================================================
# 1. SHIP VOCABULARY
# ==============================================================================
SHIP_VOCAB_PATH = "ship_vocab.json"


def build_ship_vocab(df, column="Ship", path=SHIP_VOCAB_PATH):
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
    return series.map(vocab).fillna(-1).astype(int)


# ==============================================================================
# 2. LOAD AND PREPARE DATA
# ==============================================================================
csv_path = "../data_fast.csv"  # <-- update if needed
df = pd.read_csv(csv_path)

if "UBB/22" not in df.columns and "UB/22" in df.columns:
    df.rename(columns={"UB/22": "UBB/22"}, inplace=True)

target = "Legionella"
ship_col = "Ship"
all_to_drop = [
    "Legionella", "UBB/37", "UBB/22", "Be", "Al", "Ag", "Pb", "Ni"
]

X = df.drop(columns=all_to_drop, errors="ignore").copy()
X = X.apply(pd.to_numeric, errors="coerce")

y_raw = pd.to_numeric(df[target], errors="coerce")
y = (y_raw > 0).astype(int)

data = pd.concat([X, y.rename(target), df[ship_col]], axis=1).dropna()

ship_vocab = load_or_build_ship_vocab(data, column=ship_col)
data["ship_code"] = encode_ships(data[ship_col], ship_vocab)

NUMERIC_COLS = list(X.columns)
SHIP_COL_NAME = "ship_code"
FEATURE_NAMES = NUMERIC_COLS + [SHIP_COL_NAME]

X_clean = data[FEATURE_NAMES]
y_clean = data[target].values
groups_clean = data[ship_col].values

print(
    f"Clean dataset: {X_clean.shape[0]} samples, {X_clean.shape[1]} features "
    f"(including ship_code), {y_clean.sum()} positives "
    f"({100 * y_clean.mean():.1f}%), "
    f"{len(set(groups_clean))} distinct ships"
)


def make_preprocessor():
    """Scale numeric variables and one-hot encode Ship as a categorical feature."""
    return ColumnTransformer(
        transformers=[
            ("scale", StandardScaler(), NUMERIC_COLS),
            (
                "ship",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                [SHIP_COL_NAME],
            ),
        ],
        verbose_feature_names_out=False,
    )


# ==============================================================================
# 3. NESTED CV CONFIG
# ==============================================================================
OUTER_RANDOM_STATE = 99
OUTER_N_SPLITS = 5
OUTER_N_REPEATS = 2

INNER_RANDOM_STATE = 1
INNER_N_SPLITS = 3
INNER_N_REPEATS = 3

N_TRIALS = 100


def repeated_stratified_group_kfold(
    X, y, groups, n_splits, n_repeats, random_state
):
    for repeat in range(n_repeats):
        splitter = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=random_state + repeat,
        )
        for train_idx, test_idx in splitter.split(X, y, groups=groups):
            yield train_idx, test_idx


def make_inner_objective(X_outer_train, y_outer_train, groups_outer_train):
    """
    The objective receives only outer-train data. Outer-test rows are never
    passed into this function.
    """

    def objective(trial):
        solver = trial.suggest_categorical(
            "solver", ["lbfgs", "liblinear", "saga"]
        )

        if solver == "saga":
            penalty = trial.suggest_categorical(
                "penalty_saga", ["l1", "l2", "elasticnet"]
            )
        elif solver == "liblinear":
            penalty = trial.suggest_categorical(
                "penalty_liblinear", ["l1", "l2"]
            )
        else:
            penalty = "l2"

        if penalty == "elasticnet":
            l1_ratio = trial.suggest_float("l1_ratio", 0.0, 1.0)
        else:
            l1_ratio = None

        C = trial.suggest_float("C", 1e-4, 1e2, log=True)

        scores = []
        inner_splits = repeated_stratified_group_kfold(
            X_outer_train,
            y_outer_train,
            groups_outer_train,
            n_splits=INNER_N_SPLITS,
            n_repeats=INNER_N_REPEATS,
            random_state=INNER_RANDOM_STATE,
        )

        for tr_idx, val_idx in inner_splits:
            X_tr = X_outer_train.iloc[tr_idx]
            X_val = X_outer_train.iloc[val_idx]
            y_tr = y_outer_train[tr_idx]
            y_val = y_outer_train[val_idx]

            model = Pipeline([
                ("preprocess", make_preprocessor()),
                (
                    "lr",
                    LogisticRegression(
                        solver=solver,
                        penalty=penalty,
                        C=C,
                        l1_ratio=l1_ratio,
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=42,
                    ),
                ),
            ])

            model.fit(X_tr, y_tr)
            y_pred = model.predict(X_val)
            scores.append(
                f1_score(y_val, y_pred, zero_division=0)
            )

        return float(np.mean(scores))

    return objective


# ==============================================================================
# 4. RUN NESTED CV
# ==============================================================================
if __name__ == "__main__":
    outer_results = []
    n_outer_folds = OUTER_N_SPLITS * OUTER_N_REPEATS

    outer_splits = repeated_stratified_group_kfold(
        X_clean,
        y_clean,
        groups_clean,
        n_splits=OUTER_N_SPLITS,
        n_repeats=OUTER_N_REPEATS,
        random_state=OUTER_RANDOM_STATE,
    )

    for fold_idx, (outer_train_idx, outer_test_idx) in enumerate(
        outer_splits, start=1
    ):
        X_outer_train = X_clean.iloc[outer_train_idx]
        X_outer_test = X_clean.iloc[outer_test_idx]
        y_outer_train = y_clean[outer_train_idx]
        y_outer_test = y_clean[outer_test_idx]
        groups_outer_train = groups_clean[outer_train_idx]

        train_ships = set(groups_clean[outer_train_idx])
        test_ships = set(groups_clean[outer_test_idx])
        assert train_ships.isdisjoint(test_ships), (
            "a ship leaked across train/test!"
        )

        print(
            f"\n=== Outer fold {fold_idx}/{n_outer_folds} "
            f"(train={len(outer_train_idx)} rows/{len(train_ships)} ships, "
            f"test={len(outer_test_idx)} rows/{len(test_ships)} ships) ==="
        )

        # Inner tuning: ONLY outer-train.
        objective = make_inner_objective(
            X_outer_train,
            y_outer_train,
            groups_outer_train,
        )

        study = optuna.create_study(direction="maximize")
        study.optimize(
            objective,
            n_trials=N_TRIALS,
            show_progress_bar=True,
        )

        best_params = study.best_params.copy()

        # Translate conditional Optuna parameter names into model parameters.
        solver = best_params["solver"]

        if "penalty_saga" in best_params:
            best_params["penalty"] = best_params.pop("penalty_saga")
        elif "penalty_liblinear" in best_params:
            best_params["penalty"] = best_params.pop("penalty_liblinear")
        else:
            best_params["penalty"] = "l2"

        best_params_for_model = {
            "solver": best_params["solver"],
            "penalty": best_params["penalty"],
            "C": best_params["C"],
            "l1_ratio": best_params.get("l1_ratio", None),
            "class_weight": "balanced",
            "max_iter": 1000,
            "random_state": 42,
        }

        print(
            f"  Best inner CV F1: {study.best_value:.4f}  "
            f"params: {best_params_for_model}"
        )

        # Refit on the FULL outer-train fold.
        final_model = Pipeline([
            ("preprocess", make_preprocessor()),
            (
                "lr",
                LogisticRegression(**best_params_for_model),
            ),
        ])

        final_model.fit(X_outer_train, y_outer_train)

        # Score EXACTLY ONCE on untouched outer-test data.
        y_pred = final_model.predict(X_outer_test)
        test_f1 = f1_score(
            y_outer_test,
            y_pred,
            zero_division=0,
        )

        print(
            f"  Outer-test F1 (unbiased for this fold): {test_f1:.4f}"
        )

        outer_results.append({
            "fold": fold_idx,
            "best_params": best_params_for_model,
            "inner_cv_f1": float(study.best_value),
            "outer_test_f1": float(test_f1),
            "n_train": int(len(outer_train_idx)),
            "n_test": int(len(outer_test_idx)),
        })

    # ==========================================================================
    # 5. SUMMARIZE
    # ==========================================================================
    test_scores = [
        r["outer_test_f1"] for r in outer_results
    ]

    print("\n" + "=" * 50)
    print("  NESTED CV COMPLETE")
    print("=" * 50)
    print(
        "Outer-test F1 per fold: "
        f"{[f'{s:.3f}' for s in test_scores]}"
    )
    print(
        f"Mean outer-test F1: {np.mean(test_scores):.4f}  "
        f"(+/- {np.std(test_scores):.4f})"
    )
    print(
        "\nNote: hyperparameters differed across outer folds "
        "(this is expected)."
    )
    print(
        "This mean/std is the generalization estimate for the "
        "TUNING PROCEDURE."
    )

    output = {
        "logreg": {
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

    with open("nested_cv_results_logreg.json", "w") as f:
        json.dump(output, f, indent=4)

    print("\nSaved: nested_cv_results_logreg.json")
