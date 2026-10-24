"""
Model analysis for Legionella presence using library-default hyperparameters.

Evaluates LR / SVC / CatBoost under two CV protocols:

  PROTOCOL A (ships ignored): repeated StratifiedKFold 5x10. Samples from the
    same ship can appear in both train and test, so the model can partially
    memorize ship-level signatures. This is the optimistic view.

  PROTOCOL B (ships respected): Leave-One-Ship-Out (19 folds, group=Ship).
    Each test fold is a ship never seen during training. This is the honest
    new-ship generalization view.

Defaults are used deliberately: both the TPE consensus study
(optuna_codes/tune_hyperparams.py) and the exhaustive grid scan
(optuna_codes/grid_scan.py) leave the defaults at/near the optimum, and
hyperparameter variants evaluated downstream never beat them under
ship-aware CV (see ANALYSIS.md section 1).

For both protocols, metrics are computed ONCE on pooled out-of-fold
probabilities with a fixed decision threshold of 0.5:
F1, precision, recall, and AUC (bootstrap CI: by sample for A, by ship for B).

Baselines under the same folds: constant-negative, constant-positive,
uniform random, stratified random (random = mean of 500 seed repeats).
The uniform-random AUC distribution doubles as the empirical null for
model p-values.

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
loso = LeaveOneGroupOut()
folds_loso = list(loso.split(Xdf, y, groups=groups))
print(f"n={len(y)}, pos={y.sum()}, features={Xdf.shape[1]}, ships={len(set(groups))}")

# ==============================================================================
# 2. LOAD TUNED HYPERPARAMETERS
# ==============================================================================
with open("../optuna_codes/tuned_hyperparams.json") as f:
    tuned_all = json.load(f)

print(f"\nLoaded tuning metadata: {tuned_all['meta']}")


def make_model(kind, params):
    """Build the estimator for `kind` ('lr' | 'svc' | 'catboost'); LR/SVC are
    StandardScaler pipelines, class weights absorb the 28/63 imbalance."""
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


def model_configs():
    """Yield (label, kind, params) for each model at its library defaults
    (defaults_params in tuned_hyperparams.json)."""
    for kind in ["lr", "svc", "catboost"]:
        yield f"{kind}_default", kind, dict(tuned_all[kind]["default_params"])


# ==============================================================================
# 3. CV + METRIC HELPERS
# ==============================================================================
def oof_probs_protocol_a(kind, params):
    """Repeated StratifiedKFold 5x10; per-sample probs averaged over repeats."""
    acc = np.zeros(len(y))
    for r in range(N_REPEATS):
        prob = np.zeros(len(y))
        for tr, te in StratifiedKFold(N_SPLITS, shuffle=True,
                                      random_state=42 + r).split(Xdf, y):
            m = make_model(kind, params)
            m.fit(Xdf.iloc[tr], y[tr])
            prob[te] = m.predict_proba(Xdf.iloc[te])[:, 1]
        acc += prob
    return acc / N_REPEATS


def oof_probs_protocol_b(kind, params):
    """Leave-One-Ship-Out; ship never seen in training."""
    prob = np.zeros(len(y))
    for tr, te in folds_loso:
        m = make_model(kind, params)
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


def ci_ship(prob, n=3000, seed=0):
    """95% CI for AUC via cluster bootstrap over ships (protocol B): whole ships
    are resampled so each ship's samples stay together."""
    rng = np.random.default_rng(seed)
    ships = np.array(sorted(set(groups)))
    vals = []
    for _ in range(n):
        pick = rng.choice(ships, size=len(ships), replace=True)
        idx = np.concatenate([np.where(groups == s)[0] for s in pick])
        if y[idx].sum() in (0, len(idx)):
            continue
        vals.append(roc_auc_score(y[idx], prob[idx]))
    return np.percentile(vals, [2.5, 97.5])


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

for label, kind, params in model_configs():
    results.setdefault(kind, {})[label] = {"params": params}

    prob_a = oof_probs_protocol_a(kind, params)
    m_a = classification_metrics(y, prob_a)
    ci_a = ci_sample(prob_a)
    m_a["auc_ci95"] = [float(ci_a[0]), float(ci_a[1])]
    m_a["enrichment"] = enrichment(prob_a)
    pooled[f"{label}_A"] = prob_a

    prob_b = oof_probs_protocol_b(kind, params)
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

# ==============================================================================
# 5. BASELINES UNDER BOTH PROTOCOLS
# ==============================================================================
folds_a = []
for r in range(N_REPEATS):
    folds_a += list(StratifiedKFold(N_SPLITS, shuffle=True,
                                    random_state=42 + r).split(Xdf, y))

const_neg_f1 = [f1_score(y[te], np.zeros(len(te), int), zero_division=0)
                for tr, te in folds_loso]
const_pos_f1 = [f1_score(y[te], np.ones(len(te), int), zero_division=0)
                for tr, te in folds_loso]

rng = np.random.default_rng(0)
uni = {f"{p}_{m}": [] for p in ["A", "B"] for m in ["f1", "precision", "recall", "auc"]}
strat = {f"{p}_{m}": [] for p in ["A", "B"] for m in ["f1", "precision", "recall", "auc"]}
for _ in range(BASELINE_REPEATS):
    for proto, splits in [("A", list(StratifiedKFold(N_SPLITS, shuffle=True,
                                                     random_state=int(rng.integers(1e9))
                                                     ).split(Xdf, y))),
                          ("B", folds_loso)]:
        prob_u = np.zeros(len(y)); prob_s = np.zeros(len(y))
        pred_u = np.zeros(len(y), int); pred_s = np.zeros(len(y), int)
        for tr, te in splits:
            u = rng.random(len(te)); prob_u[te] = u
            pred_u[te] = (u >= 0.5).astype(int)
            s = (rng.random(len(te)) < y[tr].mean()).astype(float); prob_s[te] = s
            pred_s[te] = s.astype(int)
        for name, pred, prob in [("u", pred_u, prob_u), ("s", pred_s, prob_s)]:
            d = uni if name == "u" else strat
            d[f"{proto}_f1"].append(f1_score(y, pred, zero_division=0))
            d[f"{proto}_precision"].append(precision_score(y, pred, zero_division=0))
            d[f"{proto}_recall"].append(recall_score(y, pred, zero_division=0))
            d[f"{proto}_auc"].append(roc_auc_score(y, prob))

def bl_row(d, proto):
    """(mean, std) per metric for one protocol — console summary of a baseline."""
    return {m: (float(np.mean(d[f"{proto}_{m}"])), float(np.std(d[f"{proto}_{m}"])))
            for m in ["f1", "precision", "recall", "auc"]}

uni_A, uni_B = bl_row(uni, "A"), bl_row(uni, "B")
strat_A, strat_B = bl_row(strat, "A"), bl_row(strat, "B")

cp_f1 = 2 * y.mean() / (1 + y.mean())
print("\n" + "=" * 70)
print(f"BASELINES (pooled metrics, threshold 0.5; random = mean+-std of "
      f"{BASELINE_REPEATS} repeats)")
print("=" * 70)
print(f"constant-negative  A&B: F1=0.000 P=0.000 R=0.000 AUC=0.500")
print(f"constant-positive  A&B: F1={cp_f1:.3f} P={y.mean():.3f} R=1.000 AUC=0.500")
for name, dA, dB in [("uniform random", uni_A, uni_B),
                     ("stratified random", strat_A, strat_B)]:
    print(f"{name:<18} A: F1={dA['f1'][0]:.3f}+-{dA['f1'][1]:.3f} "
          f"P={dA['precision'][0]:.3f}+-{dA['precision'][1]:.3f} "
          f"R={dA['recall'][0]:.3f}+-{dA['recall'][1]:.3f} "
          f"AUC={dA['auc'][0]:.3f}+-{dA['auc'][1]:.3f}")
    print(f"{name:<18} B: F1={dB['f1'][0]:.3f}+-{dB['f1'][1]:.3f} "
          f"P={dB['precision'][0]:.3f}+-{dB['precision'][1]:.3f} "
          f"R={dB['recall'][0]:.3f}+-{dB['recall'][1]:.3f} "
          f"AUC={dB['auc'][0]:.3f}+-{dB['auc'][1]:.3f}")

pvals = {}
for proto, null_key in [("A", "A_auc"), ("B", "B_auc")]:
    null = np.array(uni[null_key])
    for key, prob in pooled.items():
        if not key.endswith(f"_{proto}"):
            continue
        p = (float(np.sum(null >= roc_auc_score(y, prob))) + 1) / (BASELINE_REPEATS + 1)
        pvals[key] = p

def bl_dict(d, proto):
    """{metric: {'mean': ..., 'std': ...}} aggregated over all repeats —
    JSON summary of a baseline (must match bl_row; no raw list indexing)."""
    return {m: {"mean": float(np.mean(d[f"{proto}_{m}"])),
                "std": float(np.std(d[f"{proto}_{m}"]))}
            for m in ["f1", "precision", "recall", "auc"]}

results["baselines"] = {
    "constant_negative": {"A": {"f1": 0.0, "precision": 0.0, "recall": 0.0, "auc": 0.5},
                          "B": {"f1": 0.0, "precision": 0.0, "recall": 0.0, "auc": 0.5}},
    "constant_positive": {"A": {"f1": float(cp_f1), "precision": float(y.mean()),
                                "recall": 1.0, "auc": 0.5},
                          "B": {"f1": float(cp_f1), "precision": float(y.mean()),
                                "recall": 1.0, "auc": 0.5}},
    "uniform_random": {"A": bl_dict(uni, "A"), "B": bl_dict(uni, "B")},
    "stratified_random": {"A": bl_dict(strat, "A"), "B": bl_dict(strat, "B")},
    "n_repeats": BASELINE_REPEATS,
    "model_auc_pvalues": pvals,
}
print("\nEmpirical AUC p-values vs uniform-random null:")
for key, p in pvals.items():
    print(f"  {key:<16} p={p:.4f}")

# ==============================================================================
# 6. PER-SHIP TABLE (protocol B, ship-aware view)
# ==============================================================================
per_ship = pd.DataFrame({"ship": groups, "y": y})
for kind in ["lr", "svc", "catboost"]:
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
