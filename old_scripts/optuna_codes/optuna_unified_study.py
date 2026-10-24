"""
Unified Optuna study (LR / SVC / CatBoost) for Legionella presence.

Design (adapted for n=91, grouped by Ship):
  - OBJECTIVE: maximize pooled out-of-fold F1 over repeated StratifiedGroupKFold
    inner CV (3-fold x 5 repeats). Pooled OOF probabilities -> optimal-threshold
    F1, which is far more stable than mean-of-fold F1 at this n. AUC of the same
    OOF probabilities is stored as a trial user_attr for reference.
  - BOUNDED SPACES: ~3 params per model. Optuna explores, but the space is
    capped so trials cannot memorize inner noise.
  - CONSENSUS CHECK: for each LOSO outer fold (19 folds), a small Optuna study
    runs on the training ships only. The modal best-params across folds tells
    whether tuning is stable (high modal frequency) or landscape is flat
    (scattered picks) -> in the latter case, use defaults.
  - HONEST EVALUATION: LOSO with consensus params vs default params, threshold
    selected per fold from inner OOF of the training ships only.
  - BASELINES under the same LOSO protocol: constant-negative, constant-positive,
    uniform random (50/50), stratified random (train prevalence). Random
    baselines are averaged over many seed repeats and double as the empirical
    null for AUC p-values of the models.

Output: optuna_unified_results.json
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
# 3. INNER CV OBJECTIVE (pooled OOF F1 at optimal threshold)
# ==============================================================================
INNER_SPLITS, INNER_REPEATS = 3, 5
CONSENSUS_SPLITS, CONSENSUS_REPEATS = 3, 2
N_TRIALS_HEADLINE = 60
N_TRIALS_CONSENSUS = 15


def grouped_splits(X_, y_, g_, n_splits, n_repeats, seed=1):
    for r in range(n_repeats):
        for tr, te in StratifiedGroupKFold(
            n_splits, shuffle=True, random_state=seed + r
        ).split(X_, y_, groups=g_):
            yield tr, te


def oof_probs(kind, params, X_, y_, g_, n_splits, n_repeats, seed=1):
    prob = np.zeros(len(y_))
    for tr, te in grouped_splits(X_, y_, g_, n_splits, n_repeats, seed):
        m = make_model(kind, params)
        m.fit(X_.iloc[tr], y_[tr])
        prob[te] = m.predict_proba(X_.iloc[te])[:, 1]
    return prob


def f1_at_best_threshold(y_true, prob):
    best_f1, best_t = 0.0, 0.5
    for t in np.unique(prob):
        f1 = f1_score(y_true, (prob >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_f1, best_t


def make_objective(kind, n_splits, n_repeats):
    def objective(trial):
        params = sample_params(kind, trial)
        prob = oof_probs(kind, params, Xdf, y, groups, n_splits, n_repeats)
        f1, _ = f1_at_best_threshold(y, prob)
        trial.set_user_attr("auc", roc_auc_score(y, prob))
        return f1
    return objective


def ship_bootstrap_ci(prob, n=2000, seed=0):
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


# ==============================================================================
# 4. HEADLINE STUDIES (full data; model-selection view)
# ==============================================================================
headline = {}
for kind in ["lr", "svc", "catboost"]:
    print(f"\n=== Headline study: {kind.upper()} "
          f"({N_TRIALS_HEADLINE} trials, inner {INNER_SPLITS}x{INNER_REPEATS} grouped) ===")
    study = optuna.create_study(direction="maximize",
                                sampler=TPESampler(seed=0, n_startup_trials=15))
    study.optimize(make_objective(kind, INNER_SPLITS, INNER_REPEATS),
                   n_trials=N_TRIALS_HEADLINE, show_progress_bar=False)

    best = study.best_params
    prob = oof_probs(kind, best, Xdf, y, groups, INNER_SPLITS, INNER_REPEATS)
    f1, thr = f1_at_best_threshold(y, prob)
    auc = roc_auc_score(y, prob)
    ci = ship_bootstrap_ci(prob)
    print(f"  best F1={f1:.3f} @thr={thr:.3f}  AUC={auc:.3f}  CI95=[{ci[0]:.3f},{ci[1]:.3f}]")
    print(f"  params: {best}")

    top = sorted(study.trials, key=lambda t: t.value, reverse=True)[:5]
    print("  top-5 trials (F1 | AUC | params):")
    for t in top:
        print(f"    {t.value:.3f} | {t.user_attrs['auc']:.3f} | {t.params}")

    try:
        imp = optuna.importance.get_param_importances(study)
        print(f"  param importance: {imp}")
    except Exception as e:
        print(f"  param importance unavailable: {e}")

    # default baseline on the same inner protocol
    prob_def = oof_probs(kind, DEFAULTS[kind], Xdf, y, groups,
                         INNER_SPLITS, INNER_REPEATS)
    f1_def, thr_def = f1_at_best_threshold(y, prob_def)
    print(f"  defaults {DEFAULTS[kind]}: F1={f1_def:.3f} @thr={thr_def:.3f} "
          f"AUC={roc_auc_score(y, prob_def):.3f}")

    headline[kind] = {
        "best_params": best,
        "best_value_f1": float(study.best_value),
        "f1_at_best_threshold": float(f1),
        "threshold": float(thr),
        "auc": float(auc),
        "auc_ci95": [float(ci[0]), float(ci[1])],
        "default_f1": float(f1_def),
        "default_auc": float(roc_auc_score(y, prob_def)),
        "top5": [{"f1": float(t.value), "auc": float(t.user_attrs["auc"]),
                  "params": t.params} for t in top],
    }

# ==============================================================================
# 5. CONSENSUS PARAMS ACROSS LOSO OUTER FOLDS
# ==============================================================================
logo = LeaveOneGroupOut()
consensus = {}
for kind in ["lr", "svc", "catboost"]:
    picks, inner_f1s = [], []
    print(f"\n=== Consensus study: {kind.upper()} across 19 LOSO folds ===")
    for i, (tr, te) in enumerate(logo.split(Xdf, y, groups=groups), 1):
        study = optuna.create_study(direction="maximize",
                                    sampler=TPESampler(seed=i, n_startup_trials=5))
        X_tr, y_tr, g_tr = Xdf.iloc[tr], y[tr], groups[tr]

        def fold_objective(trial):
            params = sample_params(kind, trial)
            prob = oof_probs(kind, params, X_tr, y_tr, g_tr,
                             CONSENSUS_SPLITS, CONSENSUS_REPEATS)
            f1, _ = f1_at_best_threshold(y_tr, prob)
            return f1

        study.optimize(fold_objective, n_trials=N_TRIALS_CONSENSUS,
                       show_progress_bar=False)
        picks.append(study.best_params)
        inner_f1s.append(study.best_value)

    # continuous params -> median across folds (mode is meaningless for
    # scattered floats); discrete params -> mode + frequency (stability signal)
    DISCRETE = {"gamma", "kernel", "depth"}
    modal = {}
    for key in picks[0]:
        vals = [p[key] for p in picks]
        if key in DISCRETE:
            top = Counter(str(v) for v in vals).most_common(1)[0]
            modal[key] = {"value": top[0], "frequency": top[1] / len(vals)}
        else:
            modal[key] = {"value": float(np.median(vals)), "frequency": None}
    print(f"  picks: {picks}")
    print(f"  consensus params (median/mode): {modal}")
    consensus[kind] = {"picks": picks, "modal": modal,
                       "mean_inner_f1": float(np.mean(inner_f1s))}

# ==============================================================================
# 6. HONEST LOSO EVALUATION: consensus params vs defaults
# ==============================================================================
def loso_eval(kind, params):
    """Pooled LOSO OOF probs; per-fold threshold from training-ship inner OOF."""
    prob = np.zeros(len(y))
    f1s = []
    for tr, te in logo.split(Xdf, y, groups=groups):
        m = make_model(kind, params)
        m.fit(Xdf.iloc[tr], y[tr])
        prob[te] = m.predict_proba(Xdf.iloc[te])[:, 1]
        prob_tr = oof_probs(kind, params, Xdf.iloc[tr], y[tr], groups[tr],
                            CONSENSUS_SPLITS, CONSENSUS_REPEATS)
        _, t = f1_at_best_threshold(y[tr], prob_tr)
        f1s.append(f1_score(y[te], (prob[te] >= t).astype(int), zero_division=0))
    auc = roc_auc_score(y, prob)
    ci = ship_bootstrap_ci(prob)
    return prob, auc, ci, f1s


print("\n" + "=" * 70)
print("HONEST LOSO EVALUATION (threshold from training folds only)")
print("=" * 70)
final = {}
for kind in ["lr", "svc", "catboost"]:
    row = {}
    for label, params in [("default", DEFAULTS[kind]),
                          ("tuned", {k: v["value"]
                                     for k, v in consensus[kind]["modal"].items()})]:
        params = dict(params)
        for k in params:
            if k == "depth":
                params[k] = int(float(params[k]))
            elif k in ("C", "learning_rate", "l2_leaf_reg"):
                params[k] = float(params[k])
            elif k in ("gamma", "kernel"):
                params[k] = str(params[k])
        _, auc, ci, f1s = loso_eval(kind, params)
        row[label] = {"params": params, "auc": float(auc),
                      "auc_ci95": [float(ci[0]), float(ci[1])],
                      "f1_mean": float(np.mean(f1s)), "f1_std": float(np.std(f1s))}
        print(f"{kind:<9} {label:<8} AUC={auc:.3f} CI95=[{ci[0]:.3f},{ci[1]:.3f}] "
              f"F1={np.mean(f1s):.3f}+-{np.std(f1s):.3f}  {params}")
    final[kind] = row

# ==============================================================================
# 6b. BASELINES UNDER THE SAME LOSO PROTOCOL
# ==============================================================================
BASELINE_REPEATS = 500

folds = list(logo.split(Xdf, y, groups=groups))

# --- constant baselines (deterministic) ---
const_neg_f1 = [f1_score(y[te], np.zeros(len(te), int), zero_division=0)
                for tr, te in folds]
const_pos_f1 = [f1_score(y[te], np.ones(len(te), int), zero_division=0)
                for tr, te in folds]
const_pos_auc = 0.5  # constant scores -> AUC 0.5 by definition

# --- random baselines (repeated) ---
rng = np.random.default_rng(0)
uni_aucs, uni_f1s, strat_aucs, strat_f1s = [], [], [], []
for _ in range(BASELINE_REPEATS):
    prob_u = np.zeros(len(y))
    prob_s = np.zeros(len(y))
    pred_u = np.zeros(len(y), int)
    pred_s = np.zeros(len(y), int)
    for tr, te in folds:
        p_train = y[tr].mean()
        u = rng.random(len(te))
        prob_u[te] = u
        pred_u[te] = (u >= 0.5).astype(int)
        s = (rng.random(len(te)) < p_train).astype(float)
        prob_s[te] = s
        pred_s[te] = s.astype(int)
    uni_aucs.append(roc_auc_score(y, prob_u))
    strat_aucs.append(roc_auc_score(y, prob_s))
    uni_f1s.append(f1_score(y, pred_u, zero_division=0))
    strat_f1s.append(f1_score(y, pred_s, zero_division=0))

print("\n" + "=" * 70)
print(f"BASELINES (same LOSO folds; random = mean of {BASELINE_REPEATS} repeats)")
print("=" * 70)
print(f"constant-negative : AUC=0.500  F1={np.mean(const_neg_f1):.3f}+-{np.std(const_neg_f1):.3f}")
print(f"constant-positive : AUC={const_pos_auc:.3f}  F1={np.mean(const_pos_f1):.3f}+-{np.std(const_pos_f1):.3f}")
print(f"uniform random    : AUC={np.mean(uni_aucs):.3f}+-{np.std(uni_aucs):.3f}  "
      f"F1={np.mean(uni_f1s):.3f}+-{np.std(uni_f1s):.3f}")
print(f"stratified random : AUC={np.mean(strat_aucs):.3f}+-{np.std(strat_aucs):.3f}  "
      f"F1={np.mean(strat_f1s):.3f}+-{np.std(strat_f1s):.3f}")

# empirical p-values: P(random AUC >= model AUC), +1 correction
print("\nEmpirical AUC p-values vs uniform-random null:")
pvals = {}
null = np.array(uni_aucs)
for kind in ["lr", "svc", "catboost"]:
    for label in ["default", "tuned"]:
        auc_m = final[kind][label]["auc"]
        p = (float(np.sum(null >= auc_m)) + 1) / (BASELINE_REPEATS + 1)
        pvals[f"{kind}_{label}"] = p
        print(f"  {kind:<9} {label:<8} AUC={auc_m:.3f}  p={p:.4f}")

baselines = {
    "constant_negative": {"auc": 0.5, "f1_mean": float(np.mean(const_neg_f1)),
                          "f1_std": float(np.std(const_neg_f1))},
    "constant_positive": {"auc": const_pos_auc, "f1_mean": float(np.mean(const_pos_f1)),
                          "f1_std": float(np.std(const_pos_f1))},
    "uniform_random": {"auc_mean": float(np.mean(uni_aucs)),
                       "auc_std": float(np.std(uni_aucs)),
                       "f1_mean": float(np.mean(uni_f1s)),
                       "f1_std": float(np.std(uni_f1s))},
    "stratified_random": {"auc_mean": float(np.mean(strat_aucs)),
                          "auc_std": float(np.std(strat_aucs)),
                          "f1_mean": float(np.mean(strat_f1s)),
                          "f1_std": float(np.std(strat_f1s))},
    "n_repeats": BASELINE_REPEATS,
    "model_auc_pvalues": pvals,
}

# ==============================================================================
# 7. SAVE
# ==============================================================================
output = {"headline_studies": headline, "consensus": consensus, "loso_eval": final,
          "baselines": baselines}
with open("optuna_unified_results.json", "w") as f:
    json.dump(output, f, indent=4, default=str)
print("\nSaved: optuna_unified_results.json")
