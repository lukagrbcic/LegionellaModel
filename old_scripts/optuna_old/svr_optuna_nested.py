"""
True nested cross-validation for SVR hyperparameter tuning + evaluation.

Outer loop: Leave-One-Ship-Out (18 folds, 1 per ship).
Inner loop: GroupKFold on outer-train ships (3 folds).
Optuna searches only on outer-train data (15 trials per outer fold).
Winning parameters refit on full outer-train fold.
Untouched outer-test fold scored exactly once.

Ship is the grouping variable and is EXCLUDED from features (used only for grouping).
This avoids leakage: ships in test folds never appear in training.

Output: nested_cv_results_svr.json
"""

import json
import logging
import warnings

import numpy as np
import pandas as pd
import optuna
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")
logging.getLogger("optuna").setLevel(logging.WARNING)


# ==============================================================================
# 2. LOAD AND PREPARE DATA
# ==============================================================================
csv_path = "../data_category.csv"
df = pd.read_csv(csv_path)

target = "Legionella"
ship_col = "Ship"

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

X = df.drop(columns=all_to_drop, errors="ignore").apply(
    pd.to_numeric, errors="coerce"
)

y_raw = pd.to_numeric(df[target], errors="coerce")
y = y_raw.values  # continuous target for regression

data = pd.concat([X, pd.Series(y, name=target), df[ship_col]], axis=1).dropna()

# Ship used ONLY for grouping (LeaveOneGroupOut), NOT as a feature
X_clean = data[list(X.columns)]
y_clean = data[target].values
groups_clean = data[ship_col].values

print(
    f"Clean dataset: {X_clean.shape[0]} samples, {X_clean.shape[1]} features "
    f"(ship EXCLUDED from features, used only for grouping), "
    f"target range [{y_clean.min():.0f}, {y_clean.max():.0f}], "
    f"{len(set(groups_clean))} distinct ships"
)


def make_preprocessor():
    """Scale numeric variables only. Ship is excluded from features."""
    return ColumnTransformer(
        transformers=[
            ("scale", StandardScaler(), list(X.columns)),
        ],
        verbose_feature_names_out=False,
    )


# ==============================================================================
# 3. NESTED CV CONFIG (TUNED FOR n=91, 18 ships)
# ==============================================================================
OUTER_RANDOM_STATE = 99

INNER_RANDOM_STATE = 1
INNER_N_SPLITS = 3          # GroupKFold on outer-train ships

N_TRIALS = 15               # per outer fold (18 outer × 15 × 3 inner = 810 fits)
# Using LeaveOneGroupOut for outer = 18 folds


def group_kfold_splits(X, y, groups, n_splits, random_state):
    """GroupKFold with shuffle via random seed."""
    splitter = GroupKFold(n_splits=n_splits)
    # GroupKFold doesn't shuffle, but groups are randomly assigned per outer fold
    for train_idx, val_idx in splitter.split(X, y, groups=groups):
        yield train_idx, val_idx


def make_inner_objective(X_outer_train, y_outer_train, groups_outer_train):
    """
    The objective receives only outer-train data. Outer-test rows are never
    passed into this function.
    """

    def objective(trial):
        C = trial.suggest_float("C", 1e-3, 1e3, log=True)
        epsilon = trial.suggest_float("epsilon", 1e-3, 1e1, log=True)
        gamma = trial.suggest_categorical("gamma", ["scale", "auto"])
        kernel = trial.suggest_categorical("kernel", ["rbf", "linear", "sigmoid"])

        scores = []
        inner_splits = group_kfold_splits(
            X_outer_train,
            y_outer_train,
            groups_outer_train,
            n_splits=INNER_N_SPLITS,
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
                    "svr",
                    SVR(
                        C=C,
                        kernel=kernel,
                        gamma=gamma,
                        epsilon=epsilon,
                    ),
                ),
            ])

            model.fit(X_tr, y_tr)
            y_pred = model.predict(X_val)
            scores.append(r2_score(y_val, y_pred))

        return float(np.mean(scores))

    return objective


# ==============================================================================
# 4. RUN NESTED CV
# ==============================================================================
if __name__ == "__main__":
    outer_results = []

    outer_splitter = LeaveOneGroupOut()

    for fold_idx, (outer_train_idx, outer_test_idx) in enumerate(
        outer_splitter.split(X_clean, y_clean, groups=groups_clean), start=1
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
            f"\n=== Outer fold {fold_idx}/18 "
            f"(train={len(outer_train_idx)} rows/{len(train_ships)} ships, "
            f"test={len(outer_test_idx)} rows/{len(test_ships)} ships) ==="
        )
        print(f"  Test ship(s): {test_ships}")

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

        print(
            f"  Best inner CV R²: {study.best_value:.4f}  "
            f"params: {best_params}"
        )

        # Refit on the FULL outer-train fold.
        final_model = Pipeline([
            ("preprocess", make_preprocessor()),
            (
                "svr",
                SVR(
                    **best_params,
                ),
            ),
        ])

        final_model.fit(X_outer_train, y_outer_train)

        # Score EXACTLY ONCE on untouched outer-test data.
        y_pred = final_model.predict(X_outer_test)
        test_r2 = r2_score(y_outer_test, y_pred)
        test_mae = mean_absolute_error(y_outer_test, y_pred)
        test_rmse = np.sqrt(mean_squared_error(y_outer_test, y_pred))

        print(
            f"  Outer-test R²: {test_r2:.4f}, MAE: {test_mae:.2f}, RMSE: {test_rmse:.2f}"
        )

        outer_results.append({
            "fold": fold_idx,
            "test_ships": list(test_ships),
            "best_params": best_params,
            "inner_cv_r2": float(study.best_value),
            "outer_test_r2": float(test_r2),
            "outer_test_mae": float(test_mae),
            "outer_test_rmse": float(test_rmse),
            "n_train": int(len(outer_train_idx)),
            "n_test": int(len(outer_test_idx)),
        })

    # ==========================================================================
    # 5. SUMMARIZE
    # ==========================================================================
    test_r2_scores = [r["outer_test_r2"] for r in outer_results]
    test_mae_scores = [r["outer_test_mae"] for r in outer_results]
    test_rmse_scores = [r["outer_test_rmse"] for r in outer_results]

    print("\n" + "=" * 50)
    print("  NESTED CV COMPLETE (Leave-One-Ship-Out)")
    print("=" * 50)
    print(
        "Outer-test R² per fold: "
        f"{[f'{s:.3f}' for s in test_r2_scores]}"
    )
    print(
        "Outer-test MAE per fold: "
        f"{[f'{s:.2f}' for s in test_mae_scores]}"
    )
    print(
        f"Mean outer-test R²: {np.mean(test_r2_scores):.4f}  "
        f"(+/- {np.std(test_r2_scores):.4f})"
    )
    print(
        f"Mean outer-test MAE: {np.mean(test_mae_scores):.2f}  "
        f"(+/- {np.std(test_mae_scores):.2f})"
    )
    print(
        f"Mean outer-test RMSE: {np.mean(test_rmse_scores):.2f}  "
        f"(+/- {np.std(test_rmse_scores):.2f})"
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
        "svr": {
            "target": target,
            "stage": "nested_cv",
            "outer_cv": {
                "scheme": "LeaveOneGroupOut (group=Ship)",
                "n_folds": 18,
            },
            "inner_cv": {
                "scheme": "GroupKFold (group=Ship)",
                "n_splits": INNER_N_SPLITS,
                "random_state": INNER_RANDOM_STATE,
            },
            "per_fold_results": outer_results,
            "metrics": {
                "r2_score_mean": float(np.mean(test_r2_scores)),
                "r2_score_std": float(np.std(test_r2_scores)),
                "mae_mean": float(np.mean(test_mae_scores)),
                "mae_std": float(np.std(test_mae_scores)),
                "rmse_mean": float(np.mean(test_rmse_scores)),
                "rmse_std": float(np.std(test_rmse_scores)),
            },
        }
    }

    with open("nested_cv_results_svr.json", "w") as f:
        json.dump(output, f, indent=4)

    print("\nSaved: nested_cv_results_svr.json")