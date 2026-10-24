"""
Optuna hyperparameter tuning for LR / SVC / CatBoost (Legionella presence).

Saves the tuned hyperparameters to tuned_hyperparams.json for downstream
analysis (see model_scripts/model_analysis.py). This script does NOT evaluate
final generalization performance - it only selects parameters.

Procedure (adapted for n=91, grouped by Ship):
  - OBJECTIVE: maximize pooled out-of-fold F1 at the fixed deployment threshold
    (0.5) over repeated StratifiedGroupKFold inner CV (3-fold x 5 repeats).
    Pooled OOF probabilities give a single F1, far more stable than
    mean-of-fold F1 at this n, and selection matches deployment (no threshold
    search -> no winner's curse at a cut-point that is never used).
  - HEADLINE STUDY: 60 TPE trials per model on the full data (model-selection
    view; shows the shape of the objective landscape).
  - CONSENSUS STUDY: for each LOSO outer fold (19 folds), a small Optuna study
    (15 trials) runs on the training ships only. Continuous params are
    summarized by the median across folds, discrete params by the mode; the
    modal frequency of discrete params is a stability diagnostic (low frequency
    = flat landscape = prefer defaults).

Output: tuned_hyperparams.json
"""

import json
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import optuna
from catboost import CatBoostClassifier
from optuna.samplers import TPESampler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

# ==============================================================================
# 1. DATA
# ==============================================================================
csv_path = "../data_category.csv"
df = pd.read_csv(csv_path)

target = "Legionella"
ship_col = "Ship"

all_to_drop = ["Legionella", "UBB37", "UBB22", "Be", "Al", "Ag", "Pb", "Ni", "Ship"]

X = df.drop(columns=all_to_drop, errors="ignore").apply(pd.to_numeric, errors="coerce")
y = (pd.to_numeric(df[target], errors="coerce") > 0).astype(int)
data = pd.concat([X, y.rename(target), df[ship_col]], axis=1).dropna().reset_index(drop=True)

Xdf = data[list(X.columns)]
y = data[target].values
groups = data[ship_col].values
print(f"n={len(y)}, pos={y.sum()}, features={Xdf.shape[1]}, ships={len(set(groups))}")

# ==============================================================================
# 2. MODELS / SEARCH SPACES
# ==============================================================================
DEFAULTS = {
    "lr": {"C": 1.0},
    "svc": {"C": 1.0, "gamma": "scale", "kernel": "rbf"},
    "catboost": {"learning_rate": 0.05, "depth": 4, "l2_leaf_reg": 3.0},
}


def make_model(kind, params):
    """Build the estimator for `kind` ('lr' | 'svc' | 'catboost'); LR/SVC are
    StandardScaler pipelines, class weights absorb the class imbalance."""
    if kind == "lr":
        return Pipeline([
            ("scale", StandardScaler()),
            ("lr", LogisticRegression(C=params["C"], max_iter=5000,
                                      class_weight="balanced")),
        ])
    if kind == "svc":
        return Pipeline([
            ("scale", StandardScaler()),
            ("svc", SVC(C=params["C"], gamma=params["gamma"], kernel=params["kernel"],
                        class_weight="balanced", probability=True, random_state=42)),
        ])
    return CatBoostClassifier(
        iterations=300,
        learning_rate=params["learning_rate"],
        depth=params["depth"],
        l2_leaf_reg=params["l2_leaf_reg"],
        auto_class_weights="Balanced",
        loss_function="Logloss",
        verbose=0,
        allow_writing_files=False,
        random_seed=42,
    )


def sample_params(kind, trial):
    """Draw one point from the bounded search space of `kind` via an Optuna trial."""
    if kind == "lr":
        return {"C": trial.suggest_float("C", 1e-2, 1e3, log=True)}
    if kind == "svc":
        return {
            "C": trial.suggest_float("C", 1e-2, 1e3, log=True),
            "gamma": trial.suggest_categorical("gamma", ["scale", "auto"]),
            "kernel": trial.suggest_categorical("kernel", ["rbf", "linear", "sigmoid"]),
        }
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "depth": trial.suggest_int("depth", 2, 6),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 0.5, 10.0, log=True),
    }


# ==============================================================================
# 3. INNER CV OBJECTIVE (pooled OOF F1 at the fixed deployment threshold)
# ==============================================================================
THRESHOLD = 0.5  # deployment threshold; also the tuning objective's cut-point
INNER_SPLITS, INNER_REPEATS = 3, 5
CONSENSUS_SPLITS, CONSENSUS_REPEATS = 3, 2
N_TRIALS_HEADLINE = 60
N_TRIALS_CONSENSUS = 15


def grouped_splits(X_, y_, g_, n_splits, n_repeats, seed=1):
    """Yield (train, test) index pairs: StratifiedGroupKFold(group=Ship),
    with one fresh random seed per repeat."""
    for r in range(n_repeats):
        for tr, te in StratifiedGroupKFold(
            n_splits, shuffle=True, random_state=seed + r
        ).split(X_, y_, groups=g_):
            yield tr, te


def oof_probs(kind, params, X_, y_, g_, n_splits, n_repeats, seed=1):
    """Pooled out-of-fold predicted probabilities for one param set over
    repeated grouped CV (one probability per sample, all folds combined)."""
    prob = np.zeros(len(y_))
    for tr, te in grouped_splits(X_, y_, g_, n_splits, n_repeats, seed):
        m = make_model(kind, params)
        m.fit(X_.iloc[tr], y_[tr])
        prob[te] = m.predict_proba(X_.iloc[te])[:, 1]
    return prob


def f1_at_threshold(y_true, prob):
    """F1 at the fixed deployment threshold on pooled OOF probabilities —
    the Optuna objective (no threshold search: selection matches deployment)."""
    return f1_score(y_true, (prob >= THRESHOLD).astype(int), zero_division=0)


# ==============================================================================
# 4. HEADLINE STUDIES (full data; model-selection view)
# ==============================================================================
tuned = {
    "meta": {
        "n": int(len(y)), "positives": int(y.sum()),
        "n_features": int(Xdf.shape[1]), "n_ships": int(len(set(groups))),
        "objective": f"pooled OOF F1 at threshold {THRESHOLD}, "
                     f"inner {INNER_SPLITS}-fold x {INNER_REPEATS} repeats "
                     "StratifiedGroupKFold(group=Ship)",
        "n_trials_headline": N_TRIALS_HEADLINE,
        "n_trials_consensus": N_TRIALS_CONSENSUS,
    }
}

for kind in ["lr", "svc", "catboost"]:
    print(f"\n=== Headline study: {kind.upper()} ({N_TRIALS_HEADLINE} trials) ===")
    study = optuna.create_study(direction="maximize",
                                sampler=TPESampler(seed=0, n_startup_trials=15))
    study.optimize(
        lambda trial: f1_at_threshold(
            y, oof_probs(kind, sample_params(kind, trial),
                         Xdf, y, groups, INNER_SPLITS, INNER_REPEATS)),
        n_trials=N_TRIALS_HEADLINE, show_progress_bar=False)

    best = study.best_params
    prob = oof_probs(kind, best, Xdf, y, groups, INNER_SPLITS, INNER_REPEATS)
    f1 = f1_at_threshold(y, prob)
    print(f"  best inner F1={f1:.3f}  AUC={roc_auc_score(y, prob):.3f}")
    print(f"  params: {best}")

    top = sorted(study.trials, key=lambda t: t.value, reverse=True)[:5]
    try:
        imp = dict(optuna.importance.get_param_importances(study))
    except Exception:
        imp = {}
    print(f"  param importance: {imp}")

    prob_def = oof_probs(kind, DEFAULTS[kind], Xdf, y, groups,
                         INNER_SPLITS, INNER_REPEATS)
    f1_def = f1_at_threshold(y, prob_def)
    print(f"  defaults on same inner CV: F1={f1_def:.3f}")

    tuned[kind] = {
        "default_params": DEFAULTS[kind],
        "headline_best_params": best,
        "headline_inner_f1": float(study.best_value),
        "headline_inner_f1_default": float(f1_def),
        "param_importance": imp,
        "top5_trials": [{"f1": float(t.value), "params": t.params} for t in top],
    }

# ==============================================================================
# 5. CONSENSUS PARAMS ACROSS LOSO OUTER FOLDS (honest selection)
# ==============================================================================
logo = LeaveOneGroupOut()
DISCRETE = {"gamma", "kernel", "depth"}
for kind in ["lr", "svc", "catboost"]:
    picks, inner_f1s = [], []
    print(f"\n=== Consensus study: {kind.upper()} across 19 LOSO folds ===")
    for i, (tr, te) in enumerate(logo.split(Xdf, y, groups=groups), 1):
        study = optuna.create_study(direction="maximize",
                                    sampler=TPESampler(seed=i, n_startup_trials=5))
        X_tr, y_tr, g_tr = Xdf.iloc[tr], y[tr], groups[tr]

        study.optimize(
            lambda trial: f1_at_threshold(
                y_tr, oof_probs(kind, sample_params(kind, trial),
                                X_tr, y_tr, g_tr,
                                CONSENSUS_SPLITS, CONSENSUS_REPEATS)),
            n_trials=N_TRIALS_CONSENSUS, show_progress_bar=False)
        picks.append(study.best_params)
        inner_f1s.append(study.best_value)

    consensus = {}
    for key in picks[0]:
        vals = [p[key] for p in picks]
        if key in DISCRETE:
            top = Counter(str(v) for v in vals).most_common(1)[0]
            consensus[key] = {"value": top[0], "frequency": top[1] / len(vals)}
        else:
            consensus[key] = {"value": float(np.median(vals)), "frequency": None}
    print(f"  consensus params (median/mode): {consensus}")

    tuned[kind]["consensus_params"] = consensus
    tuned[kind]["consensus_picks_per_fold"] = picks
    tuned[kind]["consensus_mean_inner_f1"] = float(np.mean(inner_f1s))

# ==============================================================================
# 6. SAVE
# ==============================================================================
with open("tuned_hyperparams.json", "w") as f:
    json.dump(tuned, f, indent=4, default=str)
print("\nSaved: tuned_hyperparams.json")
