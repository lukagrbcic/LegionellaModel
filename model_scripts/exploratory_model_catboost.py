import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from catboost import CatBoostClassifier

# ==============================================================================
# 1. LOAD AND PREPROCESS ENVIRONMENTAL DATA
# ==============================================================================
csv_path = "../data_fast.csv"  # <-- Update this path if your location changes
df = pd.read_csv(csv_path)

# Normalize column nomenclature if needed
if "UBB/22" not in df.columns and "UB/22" in df.columns:
    df.rename(columns={"UB/22": "UBB/22"}, inplace=True)

targets = ["Legionella", "UBB/37", "UBB/22"]
all_to_drop = targets + ["Be", "Al", "Ag", "Pb", "Ni"]

# Isolate features (X) and explicitly typecast to numeric
X = df.drop(columns=all_to_drop).apply(pd.to_numeric, errors="coerce")

# Target under evaluation
active_targets = ['Legionella']

# ==============================================================================
# 2. EVALUATION PIPELINE AND REPEATED SPLIT CONFIGURATION
# ==============================================================================
n_splits = 50
test_size = 0.25

# Container to accumulate all data for later multi-classifier comparison
all_results_export = {}

for target in active_targets:
    print(f"\nProcessing target: {target}")
    
    # Process target variable into binary classes
    y_raw = pd.to_numeric(df[target], errors="coerce")
    y = (y_raw > 0).astype(int)
    
    # Drop rows containing NaNs globally across features and active target
    data = pd.concat([X, y], axis=1).dropna()
    X_clean = data[X.columns].values
    y_clean = data[target].values
    
    # Configure feature track naming
    feature_names = list(X.columns) if hasattr(X, 'columns') else [f"Feature_{i}" for i in range(X_clean.shape[1])]
    importance_accumulator = np.zeros(len(feature_names))
    
    # Compute inverse class frequencies dynamically to battle severe class imbalance
    num_negatives = np.sum(y_clean == 0)
    num_positives = np.sum(y_clean == 1)
    scale_pos_weight_value = num_negatives / max(1, num_positives)
    
    # Tracking containers for distribution statistics (Mean and Std Dev)
    precision_scores = []
    recall_scores = []
    f1_scores = []
    
    cm_total = np.zeros((2, 2), dtype=float)
    total_positives_test = 0
    
    # Set up reproducible stratified splits
    sss = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=42)
    
    print(f"Running {n_splits} evaluation splits...")
    for train_idx, test_idx in sss.split(X_clean, y_clean):
        X_train, X_test = X_clean[train_idx], X_clean[test_idx]
        y_train, y_test = y_clean[train_idx], y_clean[test_idx]
        
        # Define cross-validation safe data scaling and pipeline isolation
        model = Pipeline([
            ('scaler', StandardScaler()),
            ('catboost', CatBoostClassifier(
                # --- Optuna Tuned Hyperparameters ---
                iterations=100,
                learning_rate=0.00125,
                depth=9,
                l2_leaf_reg=4.8248,
                random_strength=6.2272,
                bagging_temperature=0.71483,
                
                # --- Fixed Experimental Pipeline Controls ---
                loss_function='Logloss',
                eval_metric='F1',
                scale_pos_weight=scale_pos_weight_value, 
                verbose=False,                                                       
                random_seed=42                                                       
            ))
        ])
        
        # Train model inside split scope
        model.fit(X_train, y_train)
        
        # Accumulate feature contribution importances out of the pipeline wrapper
        fitted_catboost = model.named_steps['catboost']
        importance_accumulator += fitted_catboost.get_feature_importance()
        
        # Generalization evaluations
        y_pred = model.predict(X_test)
        
        cm_total += confusion_matrix(y_test, y_pred)
        total_positives_test += y_test.sum()
        
        # Append scores to tracking arrays for variance metrics
        precision_scores.append(precision_score(y_test, y_pred, zero_division=0))
        recall_scores.append(recall_score(y_test, y_pred, zero_division=0))
        f1_scores.append(f1_score(y_test, y_pred, zero_division=0))
    
    # ==============================================================================
    # 3. STATISTICAL AGGREGATION & GRAPHICS GENERATION
    # ==============================================================================
    # Compute distribution parameters
    precision_avg, precision_std = np.mean(precision_scores), np.std(precision_scores)
    recall_avg, recall_std = np.mean(recall_scores), np.std(recall_scores)
    f1_avg, f1_std = np.mean(f1_scores), np.std(f1_scores)
    
    avg_importances = importance_accumulator / n_splits
    cm_avg = cm_total / n_splits
    avg_positives_test = total_positives_test / n_splits
    
    # Print localized verification to standard output console
    print("\n" + "="*50)
    print(f" STATISTICAL EVALUATION SUMMARY: {target}")
    print("="*50)
    print(f"Averaged Confusion Matrix:\n{cm_avg.round(2)}")
    print(f"Avg. Positives in Test Set Partition: {avg_positives_test:.2f}")
    print(f"Model Precision : {precision_avg:.4f} ± {precision_std:.4f}")
    print(f"Model Recall    : {recall_avg:.4f} ± {recall_std:.4f}")
    print(f"Model F1-Score  : {f1_avg:.4f} ± {f1_std:.4f}")
    
    # Render and save high-resolution publication matrix plot (.pdf vector standard)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm_avg, annot=True, fmt=".2f", cmap="Greens", cbar=False,
                annot_kws={"size": 12, "weight": "bold"})
    plt.title(f"CatBoost — Averaged Confusion Matrix (50 Splits)")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.xticks([0.5, 1.5], ["0 (≤0)", "1 (>0)"])
    plt.yticks([0.5, 1.5], ["0 (≤0)", "1 (>0)"], rotation=0)
    plt.tight_layout()
    
    plot_filename = f"confusion_matrix_catboost_{target.lower()}.pdf"
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    print(f"Saved vector plot to document repository: {plot_filename}")
    plt.close()
    
    # Structure feature importances for serialization
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Average Importance (%)': avg_importances
    }).sort_values(by='Average Importance (%)', ascending=False).reset_index(drop=True)
    
    print("\n" + "-"*40)
    print("   STABILIZED FEATURE IMPORTANCES")
    print("-"*40)
    print(importance_df.to_string(index=False, float_format=lambda x: f"{x:.2f}%"))
    print("="*50 + "\n")
    
    # ==============================================================================
    # 4. JSON CONVERSION AND EXPORT SERIALIZATION
    # ==============================================================================
    # Clean and cast numpy arrays to native python primitives for structural JSON stability
    all_results_export["catboost"] = {
        "target": str(target),
        "metrics": {
            "precision_mean": float(precision_avg),
            "precision_std": float(precision_std),
            "recall_mean": float(recall_avg),
            "recall_std": float(recall_std),
            "f1_score_mean": float(f1_avg),
            "f1_score_std": float(f1_std),
            "avg_test_positives": float(avg_positives_test)
        },
        "confusion_matrix": cm_avg.tolist(),
        "feature_importances": dict(zip(importance_df['Feature'], importance_df['Average Importance (%)'].astype(float)))
    }

# Serialize compilation tracking instance to raw storage
json_filename = "metrics_catboost.json"
with open(json_filename, "w") as f:
    json.dump(all_results_export, f, indent=4)

print(f"Successfully compiled and structured metadata results into: {json_filename}")