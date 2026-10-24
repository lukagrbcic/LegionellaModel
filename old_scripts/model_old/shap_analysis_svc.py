"""
SHAP Analysis for best SVC model.

Trains the final SVC on the full filtered dataset and computes SHAP values
to explain feature importance and model behavior.

Output: shap_output/ directory with figures and SHAP values.
"""

import json
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

# ==============================================================================
# CONFIGURATION
# ==============================================================================
OUTPUT_DIR = "shap_output"
MIN_SAMPLES_PER_SHIP = 3
RANDOM_STATE = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==============================================================================
# 1. LOAD AND PREPARE DATA (matches exploratory_model_svc.py)
# ==============================================================================
csv_path = "../data_category.csv"
df = pd.read_csv(csv_path)

target = "Legionella"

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

X = df.drop(columns=all_to_drop, errors="ignore").apply(pd.to_numeric, errors="coerce")
y_raw = pd.to_numeric(df[target], errors="coerce")
y = (y_raw > 0).astype(int)

data = pd.concat([X, y.rename(target), df["Ship"]], axis=1).dropna()

ship_counts = data["Ship"].value_counts()
valid_ships = ship_counts[ship_counts >= MIN_SAMPLES_PER_SHIP].index
data = data[data["Ship"].isin(valid_ships)].copy()

print(f"Filtered to ships with ≥{MIN_SAMPLES_PER_SHIP} samples: "
      f"{data['Ship'].nunique()} ships, {len(data)} samples")

feature_names = list(X.columns)
X_clean = data[feature_names].values
y_clean = data[target].values
ships_clean = data["Ship"].values

print(f"Clean dataset: {X_clean.shape[0]} samples, {X_clean.shape[1]} features, "
      f"{y_clean.sum()} positives ({100 * y_clean.mean():.1f}%)")

# ==============================================================================
# 2. LOAD BEST HYPERPARAMETERS FROM NESTED CV
# ==============================================================================
with open("../optuna_codes/nested_cv_results_svc.json", "r") as f:
    nested_results = json.load(f)

best_params = nested_results["svc"]["per_fold_results"][0]["best_params"]
print("Best hyperparameters from nested CV (fold 1):")
for k, v in sorted(best_params.items()):
    print(f"  -> {k}: {v}")

# ==============================================================================
# 3. TRAIN FINAL MODEL ON FULL DATA
# ==============================================================================
model = Pipeline([
    ('scaler', StandardScaler()),
    ('svc', SVC(
        **best_params,
        class_weight='balanced',
        probability=True,  # needed for some SHAP explainers
        random_state=RANDOM_STATE
    ))
])

print("\nTraining final SVC on full dataset...")
model.fit(X_clean, y_clean)

# ==============================================================================
# 4. SHAP ANALYSIS
# ==============================================================================
print("Computing SHAP values...")

# For SVC with RBF kernel, use KernelExplainer (model-agnostic)
# Use a sample of training data as background for efficiency
background_sample_size = min(100, len(X_clean))
background_idx = np.random.RandomState(RANDOM_STATE).choice(
    len(X_clean), background_sample_size, replace=False
)
X_background = X_clean[background_idx]

# Create a predict function that returns probabilities for class 1
def predict_proba_fn(X):
    return model.predict_proba(X)[:, 1]

explainer = shap.KernelExplainer(predict_proba_fn, X_background)

# Compute SHAP values for all samples (can be slow, use subset for large datasets)
explain_sample_size = min(50, len(X_clean))
explain_idx = np.random.RandomState(RANDOM_STATE + 1).choice(
    len(X_clean), explain_sample_size, replace=False
)
X_explain = X_clean[explain_idx]

shap_values = explainer.shap_values(X_explain, nsamples=200)

# Save SHAP values
np.save(os.path.join(OUTPUT_DIR, "shap_values.npy"), shap_values)
np.save(os.path.join(OUTPUT_DIR, "X_explain.npy"), X_explain)
np.save(os.path.join(OUTPUT_DIR, "y_explain.npy"), y_clean[explain_idx])
np.save(os.path.join(OUTPUT_DIR, "ships_explain.npy"), ships_clean[explain_idx])

# ==============================================================================
# 5. PLOTS
# ==============================================================================
print(f"Generating plots in {OUTPUT_DIR}/...")

# 5.1 Summary plot (beeswarm)
plt.figure(figsize=(10, 8))
shap.summary_plot(
    shap_values, X_explain,
    feature_names=feature_names,
    plot_type="dot",
    show=False
)
plt.title("SHAP Summary Plot (Beeswarm) - SVC")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "shap_summary_beeswarm.pdf"), dpi=300, bbox_inches="tight")
plt.savefig(os.path.join(OUTPUT_DIR, "shap_summary_beeswarm.png"), dpi=300, bbox_inches="tight")
plt.close()

# 5.2 Summary plot (bar - mean absolute SHAP)
plt.figure(figsize=(10, 8))
shap.summary_plot(
    shap_values, X_explain,
    feature_names=feature_names,
    plot_type="bar",
    show=False
)
plt.title("SHAP Feature Importance (Mean |SHAP|) - SVC")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "shap_summary_bar.pdf"), dpi=300, bbox_inches="tight")
plt.savefig(os.path.join(OUTPUT_DIR, "shap_summary_bar.png"), dpi=300, bbox_inches="tight")
plt.close()

# 5.3 Waterfall plot for a single prediction (first sample)
plt.figure(figsize=(10, 6))
shap.plots._waterfall.waterfall_legacy(
    explainer.expected_value,
    shap_values[0],
    feature_names=feature_names,
    max_display=15,
    show=False
)
plt.title(f"SHAP Waterfall Plot - Sample {explain_idx[0]} (True: {y_clean[explain_idx[0]]}, Ship: {ships_clean[explain_idx[0]]})")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, f"shap_waterfall_sample_{explain_idx[0]}.pdf"), dpi=300, bbox_inches="tight")
plt.savefig(os.path.join(OUTPUT_DIR, f"shap_waterfall_sample_{explain_idx[0]}.png"), dpi=300, bbox_inches="tight")
plt.close()

# 5.4 Force plot for first sample
shap.force_plot(
    explainer.expected_value,
    shap_values[0],
    X_explain[0],
    feature_names=feature_names,
    matplotlib=True,
    show=False
)
plt.title(f"SHAP Force Plot - Sample {explain_idx[0]}")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, f"shap_force_sample_{explain_idx[0]}.pdf"), dpi=300, bbox_inches="tight")
plt.savefig(os.path.join(OUTPUT_DIR, f"shap_force_sample_{explain_idx[0]}.png"), dpi=300, bbox_inches="tight")
plt.close()

# 5.5 Dependence plots for top 5 features
mean_abs_shap = np.abs(shap_values).mean(axis=0)
top_features_idx = np.argsort(mean_abs_shap)[-5:][::-1]

for feat_idx in top_features_idx:
    feat_name = feature_names[feat_idx]
    plt.figure(figsize=(8, 6))
    shap.dependence_plot(
        feat_idx, shap_values, X_explain,
        feature_names=feature_names,
        show=False
    )
    plt.title(f"SHAP Dependence Plot - {feat_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"shap_dependence_{feat_name}.pdf"), dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(OUTPUT_DIR, f"shap_dependence_{feat_name}.png"), dpi=300, bbox_inches="tight")
    plt.close()

# 5.6 Decision plot (alternative view)
plt.figure(figsize=(10, 8))
shap.decision_plot(
    explainer.expected_value,
    shap_values,
    X_explain,
    feature_names=feature_names,
    show=False
)
plt.title("SHAP Decision Plot - SVC")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "shap_decision_plot.pdf"), dpi=300, bbox_inches="tight")
plt.savefig(os.path.join(OUTPUT_DIR, "shap_decision_plot.png"), dpi=300, bbox_inches="tight")
plt.close()

# ==============================================================================
# 6. EXPORT SUMMARY STATISTICS
# ==============================================================================
shap_importance = pd.DataFrame({
    "feature": feature_names,
    "mean_abs_shap": mean_abs_shap,
    "mean_shap": shap_values.mean(axis=0),
    "std_shap": shap_values.std(axis=0),
}).sort_values("mean_abs_shap", ascending=False)

shap_importance.to_csv(os.path.join(OUTPUT_DIR, "shap_feature_importance.csv"), index=False)
print("\nSHAP Feature Importance:")
print(shap_importance.to_string(index=False))

# Save explainer for later use (optional - can be large)
# import joblib
# joblib.dump(explainer, os.path.join(OUTPUT_DIR, "shap_explainer.pkl"))

print(f"\nAll SHAP outputs saved to: {OUTPUT_DIR}/")
print("Files:")
for f in sorted(os.listdir(OUTPUT_DIR)):
    print(f"  {f}")