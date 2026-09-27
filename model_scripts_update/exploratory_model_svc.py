"""
Nested exploratory evaluation for SVC.

Identical CV/evaluation structure to the CatBoost nested-CV workflow:
- outer StratifiedGroupKFold: 5 x 2
- inner StratifiedGroupKFold: 3 x 3
- 100 Optuna trials per outer fold
- Ship is the group
- outer-test ships never enter tuning
- best parameters are refit on the full outer-training fold
- outer-test scored exactly once

Output: nested_cv_results_svc_exploratory.json
"""

import json
import logging
import warnings

import numpy as np
import pandas as pd
import optuna

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")
logging.getLogger("optuna").setLevel(logging.WARNING)

CSV_PATH = "../data_fast.csv"
SHIP_VOCAB_PATH = "ship_vocab.json"

OUTER_RANDOM_STATE = 99
OUTER_N_SPLITS = 5
OUTER_N_REPEATS = 2

INNER_RANDOM_STATE = 1
INNER_N_SPLITS = 3
INNER_N_REPEATS = 3

N_TRIALS = 100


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
        return build_ship_vocab(df, column, path)


def encode_ships(series, vocab):
    return series.map(vocab).fillna(-1).astype(int)


df = pd.read_csv(CSV_PATH)

if "UBB/22" not in df.columns and "UB/22" in df.columns:
    df.rename(columns={"UB/22": "UBB/22"}, inplace=True)

target = "Legionella"
ship_col = "Ship"

drop_cols = [
    "Legionella", "UBB/37", "UBB/22",
    "Be", "Al", "Ag", "Pb", "Ni"
]

X = df.drop(columns=drop_cols + [ship_col], errors="ignore")
X = X.apply(pd.to_numeric, errors="coerce")

y_raw = pd.to_numeric(df[target], errors="coerce")
y = (y_raw > 0).astype(int)

data = pd.concat(
    [X, y.rename(target), df[ship_col]],
    axis=1
).dropna()

ship_vocab = load_or_build_ship_vocab(data, ship_col, SHIP_VOCAB_PATH)
data["ship_code"] = encode_ships(data[ship_col], ship_vocab)

NUMERIC_COLS = list(X.columns)
SHIP_COL = "ship_code"
FEATURES = NUMERIC_COLS + [SHIP_COL]

X_clean = data[FEATURES]
y_clean = data[target].values
groups_clean = data[ship_col].values

print(
    f"Clean dataset: {len(X_clean)} samples, "
    f"{len(FEATURES)} features, "
    f"{y_clean.sum()} positives ({100*y_clean.mean():.1f}%), "
    f"{len(set(groups_clean))} ships"
)


def make_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("scale", StandardScaler(), NUMERIC_COLS),
            (
                "ship",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                [SHIP_COL],
            ),
        ],
        verbose_feature_names_out=False,
    )


def repeated_sgkf(X, y, groups, n_splits, n_repeats, random_state):
    for repeat in range(n_repeats):
        splitter = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=random_state + repeat,
        )
        yield from splitter.split(X, y, groups)


def make_objective(X_train, y_train, groups_train):

    def objective(trial):
        C = trial.suggest_float("C", 1e-3, 1e3, log=True)
        gamma = trial.suggest_categorical("gamma", ["scale", "auto"])
        kernel = trial.suggest_categorical(
            "kernel", ["rbf", "linear", "sigmoid"]
        )

        scores = []

        for tr_idx, val_idx in repeated_sgkf(
            X_train, y_train, groups_train,
            INNER_N_SPLITS, INNER_N_REPEATS,
            INNER_RANDOM_STATE
        ):
            model = Pipeline([
                ("preprocess", make_preprocessor()),
                ("svc", SVC(
                    C=C,
                    gamma=gamma,
                    kernel=kernel,
                    class_weight="balanced",
                    probability=False,
                    random_state=42,
                )),
            ])

            model.fit(
                X_train.iloc[tr_idx],
                y_train[tr_idx]
            )

            pred = model.predict(X_train.iloc[val_idx])

            scores.append(
                f1_score(
                    y_train[val_idx],
                    pred,
                    zero_division=0
                )
            )

        return float(np.mean(scores))

    return objective


if __name__ == "__main__":

    results = []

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

        X_train = X_clean.iloc[train_idx]
        X_test = X_clean.iloc[test_idx]
        y_train = y_clean[train_idx]
        y_test = y_clean[test_idx]
        groups_train = groups_clean[train_idx]

        assert set(groups_clean[train_idx]).isdisjoint(
            set(groups_clean[test_idx])
        )

        print(
            f"\n=== Outer fold {fold}/{n_outer} "
            f"(train={len(train_idx)} rows, "
            f"test={len(test_idx)} rows) ==="
        )

        study = optuna.create_study(direction="maximize")
        study.optimize(
            make_objective(X_train, y_train, groups_train),
            n_trials=N_TRIALS,
            show_progress_bar=True,
        )

        params = study.best_params.copy()

        final_model = Pipeline([
            ("preprocess", make_preprocessor()),
            ("svc", SVC(
                **params,
                class_weight="balanced",
                probability=False,
                random_state=42,
            )),
        ])

        final_model.fit(X_train, y_train)
        pred = final_model.predict(X_test)

        cm = confusion_matrix(y_test, pred, labels=[0, 1])

        result = {
            "fold": fold,
            "best_params": params,
            "inner_cv_f1": float(study.best_value),
            "outer_test_f1": float(
                f1_score(y_test, pred, zero_division=0)
            ),
            "outer_test_precision": float(
                precision_score(y_test, pred, zero_division=0)
            ),
            "outer_test_recall": float(
                recall_score(y_test, pred, zero_division=0)
            ),
            "confusion_matrix": cm.tolist(),
            "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
            "n_train_ships": int(len(set(groups_train))),
            "n_test_ships": int(len(set(groups_clean[test_idx]))),
        }

        results.append(result)

        print(f"  Inner F1: {result['inner_cv_f1']:.4f}")
        print(f"  Outer F1: {result['outer_test_f1']:.4f}")

    f1s = [r["outer_test_f1"] for r in results]

    print("\n" + "=" * 60)
    print("SVC — NESTED EXPLORATORY EVALUATION")
    print("=" * 60)
    print([f"{x:.3f}" for x in f1s])
    print(f"Mean outer-test F1: {np.mean(f1s):.4f}")
    print(f"Std outer-test F1 : {np.std(f1s):.4f}")

    output = {
        "svc": {
            "target": target,
            "stage": "nested_exploratory_evaluation",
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
            "n_trials": N_TRIALS,
            "per_fold_results": results,
            "metrics": {
                "f1_score_mean": float(np.mean(f1s)),
                "f1_score_std": float(np.std(f1s)),
                "precision_mean": float(np.mean(
                    [r["outer_test_precision"] for r in results]
                )),
                "recall_mean": float(np.mean(
                    [r["outer_test_recall"] for r in results]
                )),
            },
        }
    }

    with open(
        "nested_cv_results_svc_exploratory.json", "w"
    ) as f:
        json.dump(output, f, indent=4)

    print(
        "\nSaved: nested_cv_results_svc_exploratory.json"
    )
