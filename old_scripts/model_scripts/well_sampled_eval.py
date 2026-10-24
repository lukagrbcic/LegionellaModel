"""
Well-sampled-ship analysis: does restricting to ships with >=6 samples help,
and are the small ships useful as training data?

Three variants, all with library-default hyperparameters and a fixed 0.5
threshold (defaults confirmed at/near optimum by tune_hyperparams.py and
grid_scan.py):

  VARIANT 1 - test-only restriction
      Train on ALL 91 rows (both CV protocols), compute metrics only on the
      OOF predictions of ships with >=6 samples.
  VARIANT 2 - train+test restriction (option C)
      Restrict the dataset to ships with >=6 samples, rerun both protocols
      inside it. Difference vs variant 1 isolates the training value of the
      small ships.
  VARIANT 3 - min_n sweep
      Drop all ships with fewer than min_n samples (train AND test), rerun
      Leave-One-Ship-Out, for min_n in {1, 2, 3, 4, 6, 7, 9}. Shows how
      performance degrades as training diversity is removed.

Protocols:
  A - ships ignored:  repeated StratifiedKFold 5x10 (per-sample probs averaged)
  B - ship-aware:     Leave-One-Ship-Out (19 folds / subset ships)

Output: well_sampled_metrics.json
"""

import json
import warnings

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
THRESHOLD = 0.5
N_SPLITS, N_REPEATS = 5, 10
BASELINE_REPEATS = 500
MIN_N_MAIN = 6
SWEEP_MIN_N = [1, 2, 3, 4, 6, 7, 9]

# ==============================================================================
# 1. DATA + TUNED PARAMS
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
ship_counts = pd.Series(groups).value_counts()

with open("../optuna_codes/tuned_hyperparams.json") as f:
    tuned_all = json.load(f)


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
        iterations=300, learning_rate=params["learning_rate"], depth=params["depth"],
        l2_leaf_reg=params["l2_leaf_reg"], auto_class_weights="Balanced",
        loss_function="Logloss", verbose=0, allow_writing_files=False, random_seed=42)


def oof_probs(kind, params, X_, y_, g_, protocol):
    """Pooled OOF probabilities for protocol 'A' (5x10 StratifiedKFold) or
    'B' (Leave-One-Ship-Out)."""
    n = len(y_)
    if protocol == "A":
        acc = np.zeros(n)
        for r in range(N_REPEATS):
            prob = np.zeros(n)
            for tr, te in StratifiedKFold(N_SPLITS, shuffle=True,
                                          random_state=42 + r).split(X_, y_):
                m = make_model(kind, params)
                m.fit(X_.iloc[tr], y_[tr])
                prob[te] = m.predict_proba(X_.iloc[te])[:, 1]
            acc += prob
        return acc / N_REPEATS
    prob = np.zeros(n)
    for tr, te in LeaveOneGroupOut().split(X_, y_, groups=g_):
        m = make_model(kind, params)
        m.fit(X_.iloc[tr], y_[tr])
        prob[te] = m.predict_proba(X_.iloc[te])[:, 1]
    return prob


def metrics(y_true, prob):
    """F1/precision/recall at the fixed 0.5 threshold, plus threshold-free AUC."""
    pred = (prob >= THRESHOLD).astype(int)
    return {
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "auc": float(roc_auc_score(y_true, prob)),
    }


def fmt(m):
    """One-line 'F1=... P=... R=... AUC=...' summary string for console output."""
    return (f"F1={m['f1']:.3f} P={m['precision']:.3f} R={m['recall']:.3f} "
            f"AUC={m['auc']:.3f}")


def random_baselines(X_, y_, g_, eval_mask, protos=("A", "B"),
                     n_repeats=BASELINE_REPEATS):
    """Uniform- and stratified-random baselines over pooled OOF predictions on
    the SAME CV folds the models use; metrics computed only on `eval_mask` rows.
    Returns {'uniform'|'stratified': {proto: {metric: (mean, std)}}}."""
    folds_b = (list(LeaveOneGroupOut().split(X_, y_, groups=g_))
               if "B" in protos else None)
    out = {u: {p: {m: [] for m in ("f1", "precision", "recall", "auc")}
               for p in protos} for u in ("uniform", "stratified")}
    rng = np.random.default_rng(0)
    for _ in range(n_repeats):
        for p in protos:
            if p == "A":
                splits = list(StratifiedKFold(N_SPLITS, shuffle=True,
                                              random_state=int(rng.integers(1e9))
                                              ).split(X_, y_))
            else:
                splits = folds_b
            pu = np.zeros(len(y_)); ps = np.zeros(len(y_))
            for tr, te in splits:
                pu[te] = rng.random(len(te))
                ps[te] = (rng.random(len(te)) < y_[tr].mean()).astype(float)
            for name, pv in (("uniform", pu), ("stratified", ps)):
                for k, v in metrics(y_[eval_mask], pv[eval_mask]).items():
                    out[name][p][k].append(v)
    return {u: {p: {k: (float(np.mean(v)), float(np.std(v))) for k, v in d.items()}
                for p, d in protos_d.items()}
            for u, protos_d in out.items()}


def print_baselines(rb, indent="  "):
    """Compact console summary of a random_baselines() result."""
    for p, pd_ in rb["uniform"].items():
        print(f"{indent}random[{p}]  uniform   : "
              f"F1={pd_['f1'][0]:.3f}+-{pd_['f1'][1]:.3f}  "
              f"AUC={pd_['auc'][0]:.3f}+-{pd_['auc'][1]:.3f}")
        sb = rb["stratified"][p]
        print(f"{indent}random[{p}]  stratified: "
              f"F1={sb['f1'][0]:.3f}+-{sb['f1'][1]:.3f}  "
              f"AUC={sb['auc'][0]:.3f}+-{sb['auc'][1]:.3f}")


results = {"meta": {
    "n_all": int(len(y)), "positives_all": int(y.sum()),
    "threshold": THRESHOLD,
    "min_n_main": MIN_N_MAIN,
    "protocols": {"A": f"repeated StratifiedKFold {N_SPLITS}x{N_REPEATS} (ships ignored)",
                  "B": "Leave-One-Ship-Out (ship-aware)"},
}}

# ==============================================================================
# 2. VARIANT 1 - train on all, evaluate on ships >= MIN_N_MAIN only
# ==============================================================================
mask_big = ship_counts.reindex(groups).values >= MIN_N_MAIN
y_big = y[mask_big]
cp = 2 * y_big.mean() / (1 + y_big.mean())
print(f"VARIANT 1: train all {len(y)} rows | evaluate on ships >={MIN_N_MAIN} samples: "
      f"{mask_big.sum()} rows, {y_big.sum()} pos ({y_big.mean():.1%}) | "
      f"const-pos F1={cp:.3f}")
v1 = {"subset_rows": int(mask_big.sum()), "subset_positives": int(y_big.sum()),
      "const_pos_f1": float(cp), "models": {}}
for kind in ["lr", "svc", "catboost"]:
    row = {}
    for proto in ["A", "B"]:
        prob = oof_probs(kind, tuned_all[kind]["default_params"], Xdf, y, groups, proto)
        row[proto] = metrics(y_big, prob[mask_big])
    v1["models"][kind] = row
    print(f"  {kind:<9}{'':8} A: {fmt(row['A'])} | B: {fmt(row['B'])}")
v1["random_baselines"] = random_baselines(Xdf, y, groups, mask_big, ("A", "B"))
print("  random baselines (same folds):")
print_baselines(v1["random_baselines"])
results["variant1_test_restricted"] = v1

# ==============================================================================
# 3. VARIANT 2 - train+test restricted to ships >= MIN_N_MAIN
# ==============================================================================
Xs, ys, gs = Xdf[mask_big], y[mask_big], groups[mask_big]
print(f"\nVARIANT 2: train AND test on ships >={MIN_N_MAIN} samples: "
      f"{len(ys)} rows, {ys.sum()} pos ({ys.mean():.1%}) | const-pos F1={cp:.3f}")
v2 = {"rows": int(mask_big.sum()), "positives": int(ys.sum()),
      "const_pos_f1": float(cp), "models": {}}
for kind in ["lr", "svc", "catboost"]:
    row = {}
    for proto in ["A", "B"]:
        prob = oof_probs(kind, tuned_all[kind]["default_params"], Xs, ys, gs, proto)
        row[proto] = metrics(ys, prob)
    v2["models"][kind] = row
    print(f"  {kind:<9}{'':8} A: {fmt(row['A'])} | B: {fmt(row['B'])}")
v2["random_baselines"] = random_baselines(Xs, ys, gs, np.ones(len(ys), bool), ("A", "B"))
print("  random baselines (same folds):")
print_baselines(v2["random_baselines"])
results["variant2_train_test_restricted"] = v2

# ==============================================================================
# 4. VARIANT 3 - min_n sweep (train+test restricted, protocol B, default models)
# ==============================================================================
print("\nVARIANT 3: min_n sweep (train+test restricted, protocol B, defaults)")
v3 = []
for min_n in SWEEP_MIN_N:
    keep = ship_counts[ship_counts >= min_n].index
    m = np.isin(groups, keep)
    if len(set(groups[m])) < 3:
        print(f"  min_n >= {min_n}: {len(set(groups[m]))} ships - skipped")
        continue
    row = {"min_n": min_n, "rows": int(m.sum()), "ships": int(len(set(groups[m]))),
           "positives": int(y[m].sum()), "models": {}}
    for kind in ["lr", "svc", "catboost"]:
        prob = oof_probs(kind, tuned_all[kind]["default_params"],
                         Xdf[m], y[m], groups[m], "B")
        row["models"][kind] = metrics(y[m], prob)
    row["random_baselines"] = random_baselines(Xdf[m], y[m], groups[m],
                                               np.ones(len(y[m]), bool), ("B",))
    v3.append(row)
    mm = row["models"]
    print(f"  min_n>={min_n}: {row['rows']:>3} rows, {row['ships']:>2} ships | "
          f"LR AUC={mm['lr']['auc']:.3f}  SVC AUC={mm['svc']['auc']:.3f}  "
          f"CB AUC={mm['catboost']['auc']:.3f}  | random B AUC="
          f"{row['random_baselines']['uniform']['B']['auc'][0]:.3f}"
          f"+-{row['random_baselines']['uniform']['B']['auc'][1]:.3f}")
results["variant3_min_n_sweep"] = v3

# ==============================================================================
# 5. SAVE
# ==============================================================================
with open("well_sampled_metrics.json", "w") as f:
    json.dump(results, f, indent=4)
print("\nSaved: well_sampled_metrics.json")
