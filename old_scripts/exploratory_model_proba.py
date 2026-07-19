import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from tabpfn import TabPFNClassifier
from sklearn.svm import SVC
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import *
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
# =========================
# 1. Load data
# =========================
csv_path = "data_fast.csv"  # <-- update path
df = pd.read_csv(csv_path)

if "UBB/22" not in df.columns and "UB/22" in df.columns:
    df.rename(columns={"UB/22": "UBB/22"}, inplace=True)

targets = ["Legionella", "UBB/37", "UBB/22"]
# X = df.drop(columns=targets).apply(pd.to_numeric, errors="coerce")



all_to_drop = targets + ["Be", "Al", "Ag", "Pb", "Ni"]

# Create X by dropping all of them from df at the same time
X = df.drop(columns=all_to_drop).apply(pd.to_numeric, errors="coerce")
targets = ['Legionella']

# =========================
# 2. Repeated split config
# =========================
n_splits = 50
test_size = 0.25

for target in targets:
    print(f"\nProcessing target: {target}")
    
    y_raw = pd.to_numeric(df[target], errors="coerce")
    y = (y_raw > 0).astype(int)
    
    data = pd.concat([X, y], axis=1).dropna()
    X_clean = data[X.columns].values
    y_clean = data[target].values
    
    cm_total = np.zeros((2, 2), dtype=float)
    precision_total = 0
    recall_total = 0
    f1_total = 0
    random_precision_total = 0
    random_recall_total = 0
    random_f1_total = 0
    total_positives = 0
    
    sss = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size)#, random_state=42)
    
    for train_idx, test_idx in sss.split(X_clean, y_clean):
        X_train, X_test = X_clean[train_idx], X_clean[test_idx]
        y_train, y_test = y_clean[train_idx], y_clean[test_idx]
        
        # Train Random Forest
        
        # rf_params = {'n_estimators': 133, 
        #              'max_depth': 10, 'min_samples_split': 9,
        #              'min_samples_leaf': 10}
        # model = RandomForestClassifier(
        #     **rf_params
        # )
        
        model = Pipeline([
            ('scaler', StandardScaler()),
            ('svc', SVC(
                kernel='rbf',        # Radial Basis Function is great for non-linear chemical relationships
                probability=True,    # Allows you to use predict_proba later
                class_weight='balanced', 
                C=1            # Regularization parameter; lower C = more regularization
            ))
        ])
        
        # model = Pipeline([
        #     ('scaler', StandardScaler()),
        #     ('LOG', LogisticRegression(
        #     ))
        # ])
        
        # model = CatBoostClassifier()
               
                
        model.fit(X_train, y_train)
        # imps = model.feature_importances_
        # print ('run ------------------')
        # for i in range(len(X.columns)):
        #     print (X.columns[i], imps[i]*100)
        
        y_pred = model.predict(X_test)
        
        # Confusion matrix
        cm_total += confusion_matrix(y_test, y_pred)
        
        # Precision, recall, F1
        precision_total += precision_score(y_test, y_pred, zero_division=0)
        recall_total += recall_score(y_test, y_pred, zero_division=0)
        f1_total += f1_score(y_test, y_pred, zero_division=0)
        
        # Average number of positives
        total_positives += y_test.sum()
        
        # Random guessing metrics
        p_pos = y_test.mean()  # probability of 1 in this test set
        # Random guessing precision = expected TP / expected predicted positives
        # TP_random = p_pos * 0.5 * len(y_test)
        # Predicted positives = 0.5 * len(y_test)
        random_precision_total += p_pos  # expected precision = P(true positive)
        random_recall_total += 0.5       # random guessing recall = 50%
        if p_pos + 0.5 == 0:
            random_f1_total += 0
        else:
            random_f1_total += 2 * (p_pos*0.5)/(p_pos + 0.5)
    
    # Average over splits
    cm_avg = cm_total / n_splits
    precision_avg = precision_total / n_splits
    recall_avg = recall_total / n_splits
    f1_avg = f1_total / n_splits
    random_precision_avg = random_precision_total / n_splits
    random_recall_avg = random_recall_total / n_splits
    random_f1_avg = random_f1_total / n_splits
    avg_positives = total_positives / n_splits
    
    print(f"\nAveraged confusion matrix:\n{cm_avg.round(2)}")
    print(f"Average number of positives in test set: {avg_positives:.2f}")
    print(f"Model — Precision: {precision_avg:.2f}, Recall: {recall_avg:.2f}, F1: {f1_avg:.2f}")
    print(f"Random Guess — Precision: {random_precision_avg:.2f}, Recall: {random_recall_avg:.2f}, F1: {random_f1_avg:.2f}")
    
    # Plot averaged confusion matrix
    plt.figure(figsize=(6,5))
    sns.heatmap(cm_avg, annot=True, fmt=".2f", cmap="Greens", cbar=False)
    plt.title(f"{target} — Averaged Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks([0.5,1.5], ["0 (≤0)","1 (>0)"])
    plt.yticks([0.5,1.5], ["0 (≤0)","1 (>0)"], rotation=0)
    plt.tight_layout()
    plt.show()
    
    
# import pandas as pd
# import numpy as np
# from sklearn.model_selection import StratifiedShuffleSplit
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
# import matplotlib.pyplot as plt
# import seaborn as sns

# # =========================
# # 1. Load and Prep Data
# # =========================
# csv_path = "data.csv"  # <-- update path
# df = pd.read_csv(csv_path)

# if "UBB/22" not in df.columns and "UB/22" in df.columns:
#     df.rename(columns={"UB/22": "UBB/22"}, inplace=True)

# targets_ubb = ["UBB/37", "UBB/22"]
# target_final = "Legionella"

# # Clean features (X) initially
# X_orig = df.drop(columns=[target_final] + targets_ubb).apply(pd.to_numeric, errors="coerce")

# # ==========================================================
# # 2. Function to Evaluate a Target (Reusable)
# # ==========================================================
# def evaluate_model(X_data, y_data, target_name, n_splits=50, test_size=0.4):
#     cm_total = np.zeros((2, 2))
#     metrics = {"prec": 0, "rec": 0, "f1": 0}
    
#     sss = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size)
    
#     # We'll store predictions to return them if needed, 
#     # but for simplicity in a repeated split, we'll just return the last model 
#     # or a freshly trained one on the full set for the "chain".
    
#     for train_idx, test_idx in sss.split(X_data, y_data):
#         X_train, X_test = X_data[train_idx], X_data[test_idx]
#         y_train, y_test = y_data[train_idx], y_data[test_idx]
        
#         model = RandomForestClassifier(n_estimators=500, class_weight="balanced", min_samples_leaf=2)
#         model.fit(X_train, y_train)
#         y_pred = model.predict(X_test)
        
#         cm_total += confusion_matrix(y_test, y_pred)
#         metrics["prec"] += precision_score(y_test, y_pred, zero_division=0)
#         metrics["rec"] += recall_score(y_test, y_pred, zero_division=0)
#         metrics["f1"] += f1_score(y_test, y_pred, zero_division=0)

#     # Average results
#     avg_metrics = {k: v / n_splits for k, v in metrics.items()}
#     cm_avg = cm_total / n_splits
    
#     print(f"\n--- Results for {target_name} ---")
#     print(f"Precision: {avg_metrics['prec']:.2f}, Recall: {avg_metrics['rec']:.2f}, F1: {avg_metrics['f1']:.2f}")
    
#     # Plotting
#     plt.figure(figsize=(5,4))
#     sns.heatmap(cm_avg, annot=True, fmt=".2f", cmap="Blues")
#     plt.title(f"Avg Confusion Matrix: {target_name}")
#     plt.show()
    
#     return avg_metrics

# # ==========================================================
# # 3. Step-by-Step Execution
# # ==========================================================

# # A. Create Binary Labels
# df_clean = df.copy()
# for t in [target_final] + targets_ubb:
#     df_clean[t] = (pd.to_numeric(df_clean[t], errors="coerce") > 0).astype(int)

# # Drop any remaining NaNs across the whole set to keep X and Y aligned
# df_clean = df_clean.dropna()
# X_numeric = X_orig.loc[df_clean.index].values

# # B. Train UBB models and get predictions to use as features
# # Note: In a production environment, you'd use Cross-Validation to prevent leakage.
# # For this script, we'll add the UBB predictions as features for Legionella.
# for ubb in targets_ubb:
#     y_ubb = df_clean[ubb].values
    
#     # Evaluate UBB standalone
#     evaluate_model(X_numeric, y_ubb, ubb)
    
#     # Train a "feature-generator" model on the full set to augment X
#     m = RandomForestClassifier(n_estimators=500, class_weight="balanced")
#     m.fit(X_numeric, y_ubb)
#     # Add the prediction as a new feature column
#     df_clean[f"{ubb}_pred"] = m.predict(X_numeric)

# # C. Train Final Legionella Model using Original Features + UBB Predictions
# features_with_ubb = list(X_orig.columns) + [f"{ubb}_pred" for ubb in targets_ubb]
# X_final = df_clean[features_with_ubb].values
# y_final = df_clean[target_final].values

# print("\nProcessing FINAL Target: Legionella (using UBB predictions as features)")
# evaluate_model(X_final, y_final, "Legionella (Stacked)")

