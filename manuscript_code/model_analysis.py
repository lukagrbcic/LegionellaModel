"""
Model analysis for Legionella presence using library-default hyperparameters.

Evaluates LR / SVC / CatBoost under two CV protocols:

  PROTOCOL A (ships ignored): repeated StratifiedKFold 5x10. Samples from the
    same ship can appear in both train and test, so the model can partially
    memorize ship-level signatures. This is the optimistic view.

  PROTOCOL B (ships respected): Leave-One-Ship-Out (19 folds, group=Ship).
    Each test fold is a ship never seen during training. This is the honest
    new-ship generalization view.

All models use library-default hyperparameters; the only non-default
settings are class weighting (class_weight='balanced' / auto_class_weights=
'Balanced') and probability=True for the SVC.

For both protocols, metrics are computed ONCE on pooled out-of-fold
probabilities with a fixed decision threshold of 0.5:
F1, precision, recall, and AUC (bootstrap CI: by sample for A, by ship for B).
Pairwise model AUC differences under B get a paired ship-cluster bootstrap CI.

Baselines under the same folds as the models: constant-negative,
constant-positive, uniform random, stratified random (random = mean of 500
seed repeats; protocol A cycles through the models' 10 repeat fold sets).

Output: metrics_model_analysis.json, roc_curves_legionella.pdf
"""

import json
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

THRESHOLD = 0.5
N_SPLITS, N_REPEATS = 5, 10
BASELINE_REPEATS = 500

# ==============================================================================
# 1. DATA (all 91 rows; ship used only for grouping)
# ==============================================================================
csv_path = "data_category.csv"
df = pd.read_csv(csv_path)

target = "Legionella"
ship_col = "Ship"
all_to_drop = ["Legionella", "UBB37", "UBB22", "Temp_mjerenja", "Al", "Ag", "Pb", "Ni", "Ship"]

X = df.drop(columns=all_to_drop, errors="ignore").apply(pd.to_numeric, errors="coerce")
y = (pd.to_numeric(df[target], errors="coerce") > 0).astype(int)
data = pd.concat([X, y.rename(target), df[ship_col]], axis=1).dropna().reset_index(drop=True)

Xdf = data[list(X.columns)]
y = data[target].values
groups = data[ship_col].values
folds_loso = list(LeaveOneGroupOut().split(Xdf, y, groups=groups))
# Protocol A fold sets (one per repeat), shared by models and baselines.
folds_a = [list(StratifiedKFold(N_SPLITS, shuffle=True, random_state=42 + r).split(Xdf, y))
           for r in range(N_REPEATS)]
print(f"n={len(y)}, pos={y.sum()}, features={Xdf.shape[1]}, ships={len(set(groups))}")

# ==============================================================================
# 2. MODELS (library defaults; only class weighting + SVC probability set)
# ==============================================================================
KINDS = ["lr", "svc", "catboost"]


def make_model(kind):
    """Build the estimator for `kind` ('lr' | 'svc' | 'catboost'); LR/SVC are
    StandardScaler pipelines, class weights absorb the 28/63 imbalance."""
    if kind == "lr":
        return Pipeline([
            ("scale", StandardScaler()),
            ("lr", LogisticRegression(class_weight="balanced")),
        ])
    if kind == "svc":
        return Pipeline([
            ("scale", StandardScaler()),
            ("svc", SVC(class_weight="balanced", probability=True, random_state=42)),
        ])
    return CatBoostClassifier(auto_class_weights="Balanced", verbose=0,
                              allow_writing_files=False, random_seed=42)


# ==============================================================================
# 3. CV + METRIC HELPERS
# ==============================================================================
def oof_probs_protocol_a(kind):
    """Repeated StratifiedKFold 5x10; per-sample probs averaged over repeats."""
    acc = np.zeros(len(y))
    for splits in folds_a:
        prob = np.zeros(len(y))
        for tr, te in splits:
            m = make_model(kind)
            m.fit(Xdf.iloc[tr], y[tr])
            prob[te] = m.predict_proba(Xdf.iloc[te])[:, 1]
        acc += prob
    return acc / N_REPEATS


def oof_probs_protocol_b(kind):
    """Leave-One-Ship-Out; ship never seen in training."""
    prob = np.zeros(len(y))
    for tr, te in folds_loso:
        m = make_model(kind)
        m.fit(Xdf.iloc[tr], y[tr])
        prob[te] = m.predict_proba(Xdf.iloc[te])[:, 1]
    return prob


def classification_metrics(y_true, prob, threshold=THRESHOLD):
    """F1/precision/recall at a fixed decision threshold, plus threshold-free AUC."""
    pred = (prob >= threshold).astype(int)
    return {
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "auc": float(roc_auc_score(y_true, prob)),
    }


def ci_sample(prob, n=3000, seed=0):
    """95% CI for AUC via bootstrap resampling of individual samples (protocol A)."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() in (0, len(idx)):
            continue
        vals.append(roc_auc_score(y[idx], prob[idx]))
    return np.percentile(vals, [2.5, 97.5])


def ship_bootstrap_indices(n=3000, seed=0):
    """Index sets for a cluster bootstrap over ships (whole ships resampled);
    draws with a single class are skipped."""
    rng = np.random.default_rng(seed)
    ships = np.array(sorted(set(groups)))
    out = []
    for _ in range(n):
        pick = rng.choice(ships, size=len(ships), replace=True)
        idx = np.concatenate([np.where(groups == s)[0] for s in pick])
        if y[idx].sum() in (0, len(idx)):
            continue
        out.append(idx)
    return out


SHIP_BOOT = ship_bootstrap_indices()


def ci_ship(prob):
    """95% CI for AUC via cluster bootstrap over ships (protocol B)."""
    vals = [roc_auc_score(y[idx], prob[idx]) for idx in SHIP_BOOT]
    return np.percentile(vals, [2.5, 97.5])


def paired_diff_ship(prob_1, prob_2):
    """AUC(prob_1) - AUC(prob_2) with a paired ship-cluster bootstrap 95% CI
    (same resampled ships for both models)."""
    d = [roc_auc_score(y[idx], prob_1[idx]) - roc_auc_score(y[idx], prob_2[idx])
         for idx in SHIP_BOOT]
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"diff": float(roc_auc_score(y, prob_1) - roc_auc_score(y, prob_2)),
            "ci95": [float(lo), float(hi)]}


def enrichment(prob, quantiles=(10, 20, 30)):
    """Share of all positives captured among the top-q% highest-scored samples."""
    order = np.argsort(-prob)
    return {f"top{q}pct_capture": float(y[order[:int(np.ceil(q / 100 * len(y)))]].sum()
                                        / y.sum() * 100)
            for q in quantiles}


# ==============================================================================
# 4. MODEL EVALUATION UNDER BOTH PROTOCOLS
# ==============================================================================
pooled = {}
results = {"meta": {
    "n": int(len(y)), "positives": int(y.sum()),
    "threshold": THRESHOLD,
    "protocol_a": f"repeated StratifiedKFold {N_SPLITS}x{N_REPEATS} (ships ignored; "
                  "per-sample probs averaged over repeats)",
    "protocol_b": "Leave-One-Ship-Out (19 folds; ship held out)",
}}

PARAMS_NOTE = ("library defaults; non-default: class_weight='balanced' (LR/SVC), "
               "probability=True (SVC), auto_class_weights='Balanced' (CatBoost)")
for kind in KINDS:
    label = f"{kind}_default"
    results.setdefault(kind, {})[label] = {"params": PARAMS_NOTE}

    prob_a = oof_probs_protocol_a(kind)
    m_a = classification_metrics(y, prob_a)
    ci_a = ci_sample(prob_a)
    m_a["auc_ci95"] = [float(ci_a[0]), float(ci_a[1])]
    m_a["enrichment"] = enrichment(prob_a)
    pooled[f"{label}_A"] = prob_a

    prob_b = oof_probs_protocol_b(kind)
    m_b = classification_metrics(y, prob_b)
    ci_b = ci_ship(prob_b)
    m_b["auc_ci95"] = [float(ci_b[0]), float(ci_b[1])]
    m_b["enrichment"] = enrichment(prob_b)
    pooled[f"{label}_B"] = prob_b

    results[kind][label].update({
        "ships_ignored_A": m_a,
        "ships_respected_B": m_b,
        "leakage_gap_auc": float(m_a["auc"] - m_b["auc"]),
    })
    print(f"{label:<17} A(no ships): F1={m_a['f1']:.3f} P={m_a['precision']:.3f} "
          f"R={m_a['recall']:.3f} AUC={m_a['auc']:.3f} "
          f"[{ci_a[0]:.3f},{ci_a[1]:.3f}]")
    print(f"{'':<17} B(ship-aware): F1={m_b['f1']:.3f} P={m_b['precision']:.3f} "
          f"R={m_b['recall']:.3f} AUC={m_b['auc']:.3f} "
          f"[{ci_b[0]:.3f},{ci_b[1]:.3f}]  (AUC gap A-B = {m_a['auc'] - m_b['auc']:+.3f})")

# Paired ship-cluster bootstrap of AUC differences under protocol B.
results["paired_auc_diff_B"] = {}
print("\nPaired ship-bootstrap AUC differences (protocol B):")
for k1, k2 in [("svc", "lr"), ("svc", "catboost"), ("lr", "catboost")]:
    d = paired_diff_ship(pooled[f"{k1}_default_B"], pooled[f"{k2}_default_B"])
    results["paired_auc_diff_B"][f"{k1}_minus_{k2}"] = d
    print(f"  {k1}-{k2}: {d['diff']:+.3f} [{d['ci95'][0]:+.3f},{d['ci95'][1]:+.3f}]")

# ==============================================================================
# 5. BASELINES UNDER BOTH PROTOCOLS (same folds as the models)
# ==============================================================================
METRICS = ["f1", "precision", "recall", "auc"]
rng = np.random.default_rng(0)
uni = {f"{p}_{m}": [] for p in ["A", "B"] for m in METRICS}
strat = {f"{p}_{m}": [] for p in ["A", "B"] for m in METRICS}
for i in range(BASELINE_REPEATS):
    for proto, splits in [("A", folds_a[i % N_REPEATS]), ("B", folds_loso)]:
        prob_u = np.zeros(len(y)); prob_s = np.zeros(len(y))
        for tr, te in splits:
            prob_u[te] = rng.random(len(te))
            prob_s[te] = (rng.random(len(te)) < y[tr].mean()).astype(float)
        for d, prob in [(uni, prob_u), (strat, prob_s)]:
            for k, v in classification_metrics(y, prob).items():
                d[f"{proto}_{k}"].append(v)


def bl_dict(d, proto):
    """{metric: {'mean': ..., 'std': ...}} aggregated over all repeats."""
    return {m: {"mean": float(np.mean(d[f"{proto}_{m}"])),
                "std": float(np.std(d[f"{proto}_{m}"]))}
            for m in METRICS}


cp_f1 = 2 * y.mean() / (1 + y.mean())
print("\n" + "=" * 70)
print(f"BASELINES (pooled metrics, threshold 0.5; random = mean+-std of "
      f"{BASELINE_REPEATS} repeats)")
print("=" * 70)
print(f"constant-negative  A&B: F1=0.000 P=0.000 R=0.000 AUC=0.500")
print(f"constant-positive  A&B: F1={cp_f1:.3f} P={y.mean():.3f} R=1.000 AUC=0.500")
for name, d in [("uniform random", uni), ("stratified random", strat)]:
    for proto in ["A", "B"]:
        b = bl_dict(d, proto)
        print(f"{name:<18} {proto}: " + " ".join(
            f"{m}={b[m]['mean']:.3f}+-{b[m]['std']:.3f}" for m in METRICS))

results["baselines"] = {
    "constant_negative": {"f1": 0.0, "precision": 0.0, "recall": 0.0, "auc": 0.5},
    "constant_positive": {"f1": float(cp_f1), "precision": float(y.mean()),
                          "recall": 1.0, "auc": 0.5},
    "uniform_random": {"A": bl_dict(uni, "A"), "B": bl_dict(uni, "B")},
    "stratified_random": {"A": bl_dict(strat, "A"), "B": bl_dict(strat, "B")},
    "n_repeats": BASELINE_REPEATS,
}

# ==============================================================================
# 6. PER-SHIP TABLE (protocol B, ship-aware view)
# ==============================================================================
per_ship = pd.DataFrame({"ship": groups, "y": y})
for kind in KINDS:
    per_ship[f"p_{kind}"] = pooled[f"{kind}_default_B"]
tab = per_ship.groupby("ship").agg(
    n=("y", "size"), pos=("y", "sum"),
    **{f"pred_{k}": (f"p_{k}", "mean") for k in ["lr", "svc", "catboost"]}).round(3)
tab["obs_rate"] = (tab["pos"] / tab["n"]).round(3)
print("\nPer-ship observed vs predicted (protocol B, default models, mean OOF prob):")
print(tab.sort_values("n", ascending=False))
results["per_ship"] = tab.reset_index().to_dict(orient="records")

# ==============================================================================
# 7. ROC FIGURE (two panels: A vs B)
# ==============================================================================
fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
colors = {"lr": "tab:blue", "svc": "tab:green", "catboost": "tab:red"}
for ax, proto, title in [(axes[0], "A", "A: ships ignored (5x10 StratifiedKFold)"),
                         (axes[1], "B", "B: ship-aware (Leave-One-Ship-Out)")]:
    for kind in ["lr", "svc", "catboost"]:
        prob = pooled[f"{kind}_default_{proto}"]
        fpr, tpr, _ = roc_curve(y, prob)
        auc = roc_auc_score(y, prob)
        ax.plot(fpr, tpr, "-", color=colors[kind],
                label=f"{kind.upper()} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], ":", color="gray", label="chance")
    ax.set_xlabel("False positive rate")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
axes[0].set_ylabel("True positive rate")
fig.suptitle(f"Legionella presence - pooled OOF ROC, threshold {THRESHOLD}", y=1.02)
fig.tight_layout()
fig.savefig("roc_curves_legionella.pdf", dpi=300, bbox_inches="tight")
print("\nSaved: roc_curves_legionella.pdf")

# ==============================================================================
# 8. SAVE
# ==============================================================================
with open("metrics_model_analysis.json", "w") as f:
    json.dump(results, f, indent=4)
print("Saved: metrics_model_analysis.json")
