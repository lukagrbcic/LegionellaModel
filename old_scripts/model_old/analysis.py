import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. Load the Split JSON Metric Files
# ==========================================
files_to_load = {
    "uniform_random": "metrics_baselines.json",      # Extracted from baselines
    "stratified_random": "metrics_baselines.json",   # Extracted from baselines
    "logistic_regression": "metrics_lr.json",
    "svc": "metrics_svc.json",
    "catboost": "metrics_catboost.json"
}

raw_data = {}

# Process baseline file which holds two distinct keys
if os.path.exists("metrics_baselines.json"):
    with open("metrics_baselines.json", "r") as f:
        base_dict = json.load(f)
        if "uniform_random" in base_dict:
            raw_data["Uniform Random Baseline"] = base_dict["uniform_random"]
        if "stratified_random" in base_dict:
            raw_data["Stratified Random Baseline"] = base_dict["stratified_random"]

# Process standalone model files
model_mapping = {
    "Logistic Regression": "metrics_lr.json",
    "Support Vector Classifier (SVC)": "metrics_svc.json",
    "CatBoost Classifier": "metrics_catboost.json"
}

for model_name, filename in model_mapping.items():
    if os.path.exists(filename):
        with open(filename, "r") as f:
            model_dict = json.load(f)
            # Handle if nested by model key or raw at root
            key_to_extract = list(model_dict.keys())[0] if model_name.lower().split()[0] not in model_dict else model_name.lower().split()[0]
            
            if key_to_extract in model_dict:
                raw_data[model_name] = model_dict[key_to_extract]
            else:
                # Fallback if saved directly at root level
                raw_data[model_name] = model_dict

if not raw_data:
    raise FileNotFoundError("Could not read metrics profiles. Double check your file paths.")

# ==========================================
# 2. Parse and Construct Performance Table
# ==========================================
parsed_results = []

for model_name, entry in raw_data.items():
    metrics = entry["metrics"]
    
    parsed_results.append({
        "Model": model_name,
        "Precision": f"{metrics['precision_mean']:.4f} ± {metrics['precision_std']:.4f}",
        "Recall": f"{metrics['recall_mean']:.4f} ± {metrics['recall_std']:.4f}",
        "F1-Score": f"{metrics['f1_score_mean']:.4f} ± {metrics['f1_score_std']:.4f}",
        "Raw_F1_Mean": metrics['f1_score_mean'],
        "Raw_Recall_Mean": metrics['recall_mean'],
        "Raw_Precision_Mean": metrics['precision_mean'],
        "Confusion_Matrix": np.array(entry["confusion_matrix"])
    })

df_results = pd.DataFrame(parsed_results)

print("\n" + "="*80)
print("             MANUSCRIPT COMPARATIVE PERFORMANCE BENCHMARK")
print("="*80)
print(df_results[["Model", "Precision", "Recall", "F1-Score"]].to_string(index=False))
print("="*80 + "\n")

# ==========================================
# 3. Dynamic Automated Feedback Generation
# ==========================================
df_sorted = df_results.sort_values(by="Raw_F1_Mean", ascending=False).reset_index()
best_model = df_sorted.loc[0, "Model"]

strat_row = df_results[df_results["Model"] == "Stratified Random Baseline"]
strat_f1 = strat_row["Raw_F1_Mean"].values[0] if not strat_row.empty else 0.0

print("+" + "-"*78 + "+")
print("| GENERATED FEEDBACK REPORT (Copy the text below to return to the AI)          |")
print("+" + "-"*78 + "+")

feedback_text = f"""
Here are the experimental execution results compiled from our 50 stratified splits evaluation architecture:

--- CRITICAL METRICS SUMMARY ---
{df_results[["Model", "Precision", "Recall", "F1-Score"]].to_string(index=False)}

--- STRUCTURAL PHENOMENA OBSERVED ---
1. The top-performing configuration based on macro F1-score optimization is the {best_model}.
2. Compared to a class-imbalance baseline (Stratified Random F1: {strat_f1:.4f}), the top machine learning framework achieved an absolute performance variance delta of +{df_sorted.loc[0, 'Raw_F1_Mean'] - strat_f1:.4f}.
3. Balance tradeoffs show that the highest precision model is {df_results.sort_values(by='Raw_Precision_Mean', ascending=False).iloc[0]['Model']} at {df_results.sort_values(by='Raw_Precision_Mean', ascending=False).iloc[0]['Precision']}, while the highest recall model is {df_results.sort_values(by='Raw_Recall_Mean', ascending=False).iloc[0]['Model']} at {df_results.sort_values(by='Raw_Recall_Mean', ascending=False).iloc[0]['Recall']}.

Please use this empirical dataset distribution to write a rigorous, publication-grade results synthesis and academic discussion section analyzing why our models behaved this way given our continuous environmental chemistry feature framework.
"""
print(feedback_text.strip())
print("+" + "-"*78 + "+\n")

# ==========================================
# 4. Multi-Panel Composite Figure Generation
# ==========================================
num_models = len(df_results)
cols = 3
rows = int(np.ceil(num_models / cols))

fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.5 * rows))
axes = axes.ravel()

for idx, row in df_results.iterrows():
    ax = axes[idx]
    sns.heatmap(row["Confusion_Matrix"], annot=True, fmt=".2f", cmap="Blues", cbar=False,
                annot_kws={"size": 12, "weight": "bold"}, ax=ax)
    
    ax.set_title(row["Model"], fontsize=11, weight="bold", pad=10)
    ax.set_xlabel("Predicted Label", fontsize=9)
    ax.set_ylabel("True Label", fontsize=9)
    ax.set_xticks([0.5, 1.5], ["0 (≤0)", "1 (>0)"])
    ax.set_yticks([0.5, 1.5], ["0 (≤0)", "1 (>0)"], rotation=0)

for empty_idx in range(num_models, len(axes)):
    axes[empty_idx].axis('off')

plt.suptitle("Aggregated Confusion Matrix Structural Evolution Grid (50 Splits)", fontsize=13, weight="bold", y=0.98)
plt.tight_layout()

output_plot_path = "consolidated_evaluation_matrices.pdf"
plt.savefig(output_plot_path, dpi=300, bbox_inches='tight')
print(f"Saved global comparative matrix visualization to: {output_plot_path}")
plt.show()