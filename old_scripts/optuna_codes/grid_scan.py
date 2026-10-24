"""
Grid-scan cross-check for hyperparameter tuning (LR / SVC / CatBoost).

A transparent, deterministic alternative to the Optuna search in
tune_hyperparams.py: instead of 60 TPE trials + a 19-fold consensus study,
exhaustively scan the SAME bounded search spaces and score every grid point
with the SAME objective (pooled out-of-fold F1 at the fixed deployment
threshold 0.5, over StratifiedGroupKFold(3) inner CV grouped by Ship).

Differences vs the TPE script:
  - every grid point is evaluated (no sequential search needed in <=3 dims)
  - inner-CV repeats are AVERAGED per sample (repeated partitions smooth the
    score), rather than only the last partition surviving
  - the question answered is not "what are the best params?" but "how far are
    the defaults from the grid optimum?" — the tuning-headroom view.

Grids include each model's defaults, so 'default' is always one of the
scanned points. Only the 19 features/91 rows of ../data_category.csv are
used; Ship is a grouping variable, never a feature.

Output: grid_scan.json, grid_scan.pdf
"""

import json
import warnings
from itertools import product

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

THRESHOLD = 0.5          # fixed deployment threshold (same as tuning script)
INNER_SPLITS = 3         # grouped folds per repeat
INNER_REPEATS = 3        # partition seeds; per-sample probabilities averaged

# ==============================================================================
# 1. DATA (identical loading to tune_hyperparams.py / model_analysis.py)
# ==============================================================================
df = pd.read_csv("../data_category.csv")
target, ship_col = "Legionella", "Ship"
all_to_drop = ["Legionella", "UBB37", "UBB22", "Be", "Al", "Ag", "Pb", "Ni", "Ship"]

X = df.drop(columns=all_to_drop, errors="ignore").apply(pd.to_numeric, errors="coerce")
y = (pd.to_numeric(df[target], errors="coerce") > 0).astype(int)
data = pd.concat([X, y.rename(target), df[ship_col]], axis=1).dropna().reset_index(drop=True)
Xdf, y, groups = data[list(X.columns)], data[target].values, data[ship_col].values
print(f"n={len(y)}, pos={y.sum()}, features={Xdf.shape[1]}, ships={len(set(groups))}")

# ==============================================================================
# 2. MODELS + GRIDS (same bounded spaces as tune_hyperparams.py; defaults included)
# ==============================================================================
DEFAULTS = {
    "lr": {"C": 1.0},
    "svc": {"C": 1.0, "gamma": "scale", "kernel": "rbf"},
    "catboost": {"learning_rate": 0.05, "depth": 4, "l2_leaf_reg": 3.0},
}

GRIDS = {
    "lr": {"C": list(np.logspace(-2, 3, 11))},                       # 11 points
    "svc": {"C": list(np.logspace(-2, 3, 11)),                        # 11 x 2 x 3 = 66
            "gamma": ["scale", "auto"],
            "kernel": ["rbf", "linear", "sigmoid"]},
    "catboost": {"learning_rate": [0.01, 0.02, 0.05, 0.1, 0.2, 0.3],  # 6 x 5 x 4 = 120
                 "depth": [2, 3, 4, 5, 6],
                 "l2_leaf_reg": [0.5, 1.0, 3.0, 10.0]},
}

PRIMARY_AXIS = {"lr": "C", "svc": "C", "catboost": "learning_rate"}   # for the plots


def make_model(kind, params):
    """Build the estimator for `kind` ('lr' | 'svc' | 'catboost'); LR/SVC are
    StandardScaler pipelines, class weights absorb the class imbalance."""
    if kind == "lr":
        return Pipeline([("scale", StandardScaler()),
                         ("lr", LogisticRegression(C=params["C"], max_iter=5000,
                                                   class_weight="balanced"))])
    if kind == "svc":
        return Pipeline([("scale", StandardScaler()),
                         ("svc", SVC(C=params["C"], gamma=params["gamma"],
                                     kernel=params["kernel"], class_weight="balanced",
                                     probability=True, random_state=42))])
    return CatBoostClassifier(iterations=300, learning_rate=params["learning_rate"],
                              depth=int(params["depth"]), l2_leaf_reg=params["l2_leaf_reg"],
                              auto_class_weights="Balanced", loss_function="Logloss",
                              verbose=0, allow_writing_files=False, random_seed=42)


def grouped_splits(n_repeats, seed=1):
    """Yield (train, test) index pairs: StratifiedGroupKFold(group=Ship),
    one fresh random seed per repeat (same scheme as the tuning script)."""
    for r in range(n_repeats):
        for tr, te in StratifiedGroupKFold(INNER_SPLITS, shuffle=True,
                                           random_state=seed + r).split(Xdf, y, groups=groups):
            yield tr, te


def oof_probs_avg(kind, params):
    """Pooled OOF probabilities for one param set, AVERAGED over repeats:
    every sample ends up with one probability per repeat, and the mean is
    returned (unlike tune_hyperparams.py, where the last repeat overwrites)."""
    acc = np.zeros(len(y))
    splits = list(grouped_splits(INNER_REPEATS))
    for tr, te in splits:
        m = make_model(kind, params)
        m.fit(Xdf.iloc[tr], y[tr])
        acc[te] += m.predict_proba(Xdf.iloc[te])[:, 1]
    return acc / INNER_REPEATS


def score_params(kind, params):
    """One grid point -> (F1 @ 0.5, AUC) on averaged pooled OOF probabilities."""
    prob = oof_probs_avg(kind, params)
    f1 = f1_score(y, (prob >= THRESHOLD).astype(int), zero_division=0)
    return float(f1), float(roc_auc_score(y, prob))


# ==============================================================================
# 3. SCAN (exhaustive product grid per model)
# ==============================================================================
results = {"meta": {
    "n": int(len(y)), "positives": int(y.sum()),
    "objective": f"pooled OOF F1 at threshold {THRESHOLD}, averaged over "
                 f"{INNER_REPEATS}x StratifiedGroupKFold({INNER_SPLITS}) (group=Ship)",
    "grids": GRIDS, "defaults": DEFAULTS,
}}

for kind in ["lr", "svc", "catboost"]:
    keys = list(GRIDS[kind])
    combos = [dict(zip(keys, vals)) for vals in product(*(GRIDS[kind][k] for k in keys))]
    print(f"\n=== {kind.upper()}: {len(combos)} grid points "
          f"({len(combos) * INNER_SPLITS * INNER_REPEATS} fits) ===")

    rows = []
    for i, params in enumerate(combos, 1):
        f1, auc = score_params(kind, params)
        rows.append({"params": params, "f1": f1, "auc": auc})
        if i % 10 == 0 or i == len(combos):
            best = max(rows, key=lambda r: (r["f1"], r["auc"]))
            print(f"  {i:>3}/{len(combos)}  best so far: F1={best['f1']:.3f} {best['params']}")

    dflt = next(r for r in rows if r["params"] == DEFAULTS[kind])
    best = max(rows, key=lambda r: (r["f1"], r["auc"]))
    print(f"  default: F1={dflt['f1']:.3f} AUC={dflt['auc']:.3f} {dflt['params']}")
    print(f"  BEST   : F1={best['f1']:.3f} AUC={best['auc']:.3f} {best['params']}")
    print(f"  headroom (best - default F1): {best['f1'] - dflt['f1']:+.3f}")

    results[kind] = {"default": dflt, "best": best,
                     "headroom_f1": best["f1"] - dflt["f1"], "grid": rows}

# ==============================================================================
# 4. FIGURE — F1 @ 0.5 vs the primary axis, other params at default
#    (faint band = full grid range at that primary value)
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
panels = [("lr", "C", {}), ("svc", "C", {}), ("catboost", "learning_rate", {})]

for ax, (kind, axis, _) in zip(axes, panels):
    rows = results[kind]["grid"]
    xs = sorted({r["params"][axis] for r in rows})
    # solid line: other params at default; band: min-max across the whole grid slice
    solid = [r for r in rows if all(r["params"][k] == DEFAULTS[kind][k]
                                    for k in DEFAULTS[kind] if k != axis)]
    lo, hi, mid = [], [], []
    for x in xs:
        slice_f1 = [r["f1"] for r in rows if r["params"][axis] == x]
        lo.append(min(slice_f1)); hi.append(max(slice_f1))
        m = [r["f1"] for r in solid if r["params"][axis] == x]
        mid.append(m[0] if m else np.nan)
    ax.fill_between(xs, lo, hi, alpha=0.18, color="tab:blue", label="grid range")
    ax.plot(xs, mid, "o-", color="tab:blue", label="other params @ default")
    dx = DEFAULTS[kind][axis]
    ax.axvline(dx, color="crimson", ls="--", lw=1.2, label=f"default {dx:g}")
    ax.set_xscale("log")
    ax.set_xlabel(axis)
    ax.set_ylabel(f"F1 @ {THRESHOLD} (pooled OOF)")
    ax.set_title(f"{kind.upper()} — headroom {results[kind]['headroom_f1']:+.3f} "
                 f"(best {results[kind]['best']['f1']:.3f})")
    ax.legend(fontsize=7)
fig.suptitle("Grid scan — tuning headroom over defaults (grouped CV, pooled F1 @ 0.5)",
             y=1.02)
fig.tight_layout()
fig.savefig("grid_scan.pdf", dpi=300, bbox_inches="tight")
print("\nSaved: grid_scan.pdf")

# ==============================================================================
# 5. SAVE
# ==============================================================================
with open("grid_scan.json", "w") as f:
    json.dump(results, f, indent=4)
print("Saved: grid_scan.json")
