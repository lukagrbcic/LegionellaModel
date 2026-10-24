"""
Per-ship analysis: WHERE do the models perform well under ship-aware CV,
and WHY?

Uses Leave-One-Ship-Out out-of-fold probabilities (protocol B from
model_analysis.py) with library-default LR / SVC / CatBoost.

Part 1 - ship-level scorecard
    For each ship: observed contamination rate vs mean predicted probability,
    quadrant classification (correct-low / correct-high / MISSED / FALSE ALARM),
    and how well the ship's own samples are ranked in the pooled OOF scores
    (mean percentile of positives vs negatives).
    Ship-level ranking quality: Spearman corr and ship-level AUC across ships.

Part 2 - when do models do well?
    Relates per-ship error to ship size (n) and model agreement.

Part 3 - why (exact, LR-based)
    Logistic regression coefficients on standardized features give exact
    per-sample contributions. For each ship, the mean contribution per feature
    identifies which measurements push the ship's risk up or down, with the
    ship's actual feature values vs dataset means. (Descriptive fit on all
    data - not a performance claim.)

Output: per_ship_analysis.json, per_ship_analysis.pdf
"""

import json
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
THRESHOLD = 0.5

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
ships = np.array(sorted(set(groups)))
print(f"n={len(y)}, pos={y.sum()}, features={Xdf.shape[1]}, ships={len(ships)}")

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


# ==============================================================================
# 2. POOLED LOSO OOF PROBABILITIES (library-default models)
# ==============================================================================
folds = list(LeaveOneGroupOut().split(Xdf, y, groups=groups))
oof = {}
for kind in ["lr", "svc", "catboost"]:
    params = tuned_all[kind]["default_params"]
    prob = np.zeros(len(y))
    for tr, te in folds:
        m = make_model(kind, params)
        m.fit(Xdf.iloc[tr], y[tr])
        prob[te] = m.predict_proba(Xdf.iloc[te])[:, 1]
    oof[kind] = prob
    print(f"LOSO pooled AUC ({kind}): {roc_auc_score(y, prob):.3f}")

# ==============================================================================
# 3. PART 1 - SHIP-LEVEL SCORECARD
# ==============================================================================
ship_idx = {s: np.where(groups == s)[0] for s in ships}
rows = []
for s in ships:
    idx = ship_idx[s]
    obs = y[idx].mean()
    row = {"ship": s, "n": len(idx), "pos": int(y[idx].sum()),
           "obs_rate": round(float(obs), 3)}
    for kind in ["lr", "svc", "catboost"]:
        p = oof[kind][idx]
        row[f"pred_{kind}"] = round(float(p.mean()), 3)
        # ranking quality within pooled OOF: mean percentile of pos vs neg samples
        pct = oof[kind].argsort().argsort() / (len(y) - 1) * 100
        pos_pct = pct[idx][y[idx] == 1]
        neg_pct = pct[idx][y[idx] == 0]
        row[f"{kind}_pos_pctile"] = round(float(pos_pct.mean()), 1) if len(pos_pct) else None
        row[f"{kind}_neg_pctile"] = round(float(neg_pct.mean()), 1) if len(neg_pct) else None
    # quadrant (using LR as reference model)
    plr = row["pred_lr"]
    row["class"] = ("correct-high" if obs >= 0.5 and plr >= THRESHOLD else
                    "correct-low" if obs < 0.5 and plr < THRESHOLD else
                    "MISSED" if obs >= 0.5 else "FALSE-ALARM")
    row["abs_gap_lr"] = round(float(abs(plr - obs)), 3)
    rows.append(row)

score = pd.DataFrame(rows).sort_values("n", ascending=False)
print("\n" + "=" * 70)
print("SHIP-LEVEL SCORECARD (LOSO; quadrant vs LR @0.5)")
print("=" * 70)
print(score.to_string(index=False))

print("\nQuadrant counts (LR):")
print(score["class"].value_counts().to_string())

# ship-level ranking quality per model
def ship_level_auc(pred_means, rates):
    """AUC at the ship level: probability that two ships with different observed
    contamination rates are ranked correctly by mean predicted probability
    (ship pairs with equal rates are skipped)."""
    conc = disc = 0
    for i in range(len(rates)):
        for j in range(i + 1, len(rates)):
            if rates[i] == rates[j]:
                continue
            if (pred_means[i] > pred_means[j]) == (rates[i] > rates[j]):
                conc += 1
            else:
                disc += 1
    return conc / (conc + disc) if (conc + disc) else np.nan

ship_auc = {}
for kind in ["lr", "svc", "catboost"]:
    rho, _ = spearmanr(score[f"pred_{kind}"], score["obs_rate"])
    sau = ship_level_auc(score[f"pred_{kind}"].values, score["obs_rate"].values)
    ship_auc[kind] = {"spearman": round(float(rho), 3), "ship_auc": round(float(sau), 3)}
    print(f"ship-level ranking ({kind}): Spearman={rho:.3f}, ship-AUC={sau:.3f}")

# ==============================================================================
# 4. PART 2 - WHEN DO MODELS DO WELL?
# ==============================================================================
rho_n, _ = spearmanr(score["n"], score["abs_gap_lr"])
print(f"\nCorrelation(ship size, |LR error|): Spearman={rho_n:.3f} "
      f"({'smaller ships are harder' if rho_n < 0 else 'larger ships are harder'})")

agree = {}
for a, b in [("lr", "svc"), ("lr", "catboost"), ("svc", "catboost")]:
    rho, _ = spearmanr(score[f"pred_{a}"], score[f"pred_{b}"])
    agree[f"{a}_vs_{b}"] = round(float(rho), 3)
print(f"Model agreement on ship risk: {agree}")

# ==============================================================================
# 4b. RANDOM BASELINES on the same LOSO folds (uniform & stratified, 500 repeats)
#     Pooled sample-level F1/AUC plus the null distribution of the ship-level
#     ranking stats (Spearman, ship-AUC) that Parts 1-2 report for the models.
# ==============================================================================
RANDOM_REPEATS = 500
rng = np.random.default_rng(0)
obs_rate_ship = pd.Series(y).groupby(groups).mean().reindex(ships).values
base = {name: {m: [] for m in ("pooled_f1", "pooled_auc", "ship_spearman", "ship_auc")}
        for name in ("uniform", "stratified")}
for _ in range(RANDOM_REPEATS):
    pu = np.zeros(len(y)); ps = np.zeros(len(y))
    for tr, te in folds:
        pu[te] = rng.random(len(te))
        ps[te] = (rng.random(len(te)) < y[tr].mean()).astype(float)
    for name, pv in (("uniform", pu), ("stratified", ps)):
        b = base[name]
        b["pooled_f1"].append(f1_score(y, (pv >= THRESHOLD).astype(int), zero_division=0))
        b["pooled_auc"].append(roc_auc_score(y, pv))
        ship_mean = pd.Series(pv).groupby(groups).mean().reindex(ships).values
        b["ship_spearman"].append(spearmanr(ship_mean, obs_rate_ship)[0])
        b["ship_auc"].append(ship_level_auc(ship_mean, obs_rate_ship))

print("\n" + "=" * 70)
print(f"RANDOM BASELINES (same LOSO folds, mean+-std of {RANDOM_REPEATS} repeats)")
print("=" * 70)
for name, b in base.items():
    print(f"{name:<11} pooled F1={np.mean(b['pooled_f1']):.3f}+-{np.std(b['pooled_f1']):.3f} "
          f"AUC={np.mean(b['pooled_auc']):.3f}+-{np.std(b['pooled_auc']):.3f} | "
          f"ship Spearman={np.mean(b['ship_spearman']):.3f}+-{np.std(b['ship_spearman']):.3f} "
          f"ship-AUC={np.mean(b['ship_auc']):.3f}+-{np.std(b['ship_auc']):.3f}")
random_baselines = {
    name: {m: [round(float(np.mean(v)), 4), round(float(np.std(v)), 4)] for m, v in b.items()}
    for name, b in base.items()}
random_baselines["n_repeats"] = RANDOM_REPEATS

# ==============================================================================
# 5. PART 3 - WHY? exact LR feature contributions per ship
# ==============================================================================
scaler = StandardScaler().fit(Xdf)
Z = pd.DataFrame(scaler.transform(Xdf), columns=Xdf.columns)
expl_lr = LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced")
expl_lr.fit(Z, y)
coefs = pd.Series(expl_lr.coef_[0], index=Xdf.columns)
print("\nGlobal LR coefficients (|top 8|, descriptive fit on all data):")
print(coefs.reindex(coefs.abs().sort_values(ascending=False).head(8).index)
      .round(3).to_string())

top_feats = coefs.abs().sort_values(ascending=False).head(10).index.tolist()
contrib = Z.mul(coefs, axis=1)  # exact per-sample contribution per feature

ship_cards = {}
print("\n" + "=" * 70)
print("PER-SHIP 'WHY' (LR contributions; feat = value vs dataset mean -> push)")
print("=" * 70)
for s in ships:
    idx = ship_idx[s]
    c = contrib.iloc[idx].mean()          # mean contribution per feature
    up = c.sort_values(ascending=False).head(3)
    down = c.sort_values(ascending=False).tail(3)
    vals = Xdf.iloc[idx].mean()

    def fmt(feat_series, sign):
        parts = []
        for f, v in feat_series.items():
            parts.append(f"{f} ({vals[f]:.4g} vs {scaler.mean_[list(Xdf.columns).index(f)]:.4g}) "
                         f"{sign}{abs(v):.2f}")
        return "; ".join(parts)

    card = {
        "n": int(len(idx)), "pos": int(y[idx].sum()),
        "obs_rate": float(y[idx].mean()),
        "pred_lr": float(oof["lr"][idx].mean()),
        "class": score.loc[score["ship"] == s, "class"].iloc[0],
        "push_up": {f: round(float(v), 3) for f, v in up.items()},
        "push_down": {f: round(float(v), 3) for f, v in down.items()},
        "feature_values": {f: round(float(vals[f]), 4) for f in top_feats},
    }
    ship_cards[s] = card
    print(f"\n{s}  (n={len(idx)}, pos={int(y[idx].sum())}, "
          f"obs={y[idx].mean():.2f}, pred_lr={oof['lr'][idx].mean():.2f} "
          f"-> {card['class']})")
    print(f"  pushes UP  : {fmt(up, '+')}")
    print(f"  pushes DOWN: {fmt(down, '-')}")

# ==============================================================================
# 6. FIGURE
# ==============================================================================
fig, axes = plt.subplots(1, 2, figsize=(13.5, 6))
ax = axes[0]
colors = {"correct-high": "tab:green", "correct-low": "tab:blue",
          "MISSED": "tab:red", "FALSE-ALARM": "tab:orange"}
for _, r in score.iterrows():
    ax.scatter(r["obs_rate"], r["pred_lr"], s=40 + 28 * r["n"],
               color=colors[r["class"]], alpha=0.75, edgecolor="k", linewidth=0.5)
    ax.annotate(r["ship"].replace("MT ", ""), (r["obs_rate"], r["pred_lr"]),
                fontsize=7, xytext=(4, 3), textcoords="offset points")
ax.plot([0, 1], [0, 1], ":", color="gray")
ax.axhline(THRESHOLD, color="gray", lw=0.7, ls="--")
ax.axvline(0.5, color="gray", lw=0.7, ls="--")
ax.set_xlabel("Observed contamination rate")
ax.set_ylabel("Mean predicted probability (LR, LOSO)")
ax.set_title("Per-ship: observed vs predicted")
handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=k)
           for k, c in colors.items()]
ax.legend(handles=handles, fontsize=8, loc="upper left")

ax = axes[1]
heat = pd.DataFrame({s: contrib.loc[ship_idx[s]].mean() for s in ships}).T
heat = heat[top_feats]
im = ax.imshow(heat.values, cmap="RdBu_r", vmin=-1.2, vmax=1.2, aspect="auto")
ax.set_xticks(range(len(top_feats)))
ax.set_xticklabels(top_feats, rotation=45, ha="right", fontsize=8)
ax.set_yticks(range(len(ships)))
ax.set_yticklabels([s.replace("MT ", "") for s in ships], fontsize=7)
ax.set_title("Mean LR feature contribution per ship (red = raises risk)")
fig.colorbar(im, ax=ax, shrink=0.8)
fig.tight_layout()
fig.savefig("per_ship_analysis.pdf", dpi=300, bbox_inches="tight")
print("\nSaved: per_ship_analysis.pdf")

# ==============================================================================
# 7. SAVE
# ==============================================================================
out = {
    "meta": {"n": int(len(y)), "positives": int(y.sum()), "cv": "LOSO",
             "threshold": THRESHOLD},
    "ship_scorecard": score.to_dict(orient="records"),
    "ship_level_ranking": ship_auc,
    "random_baselines": random_baselines,
    "size_vs_error_spearman": round(float(rho_n), 3),
    "model_agreement": agree,
    "lr_coefficients": coefs.round(4).to_dict(),
    "ship_cards": ship_cards,
}
with open("per_ship_analysis.json", "w") as f:
    json.dump(out, f, indent=4)
print("Saved: per_ship_analysis.json")
