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
csv_path = "../data_fast.csv"  # <-- update path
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
    
    num_negatives = np.sum(y_clean == 0)
    num_positives = np.sum(y_clean == 1)
    scale_pos_weight_value = num_negatives / max(1, num_positives)
    
    cm_total = np.zeros((2, 2), dtype=float)
    precision_total = 0
    recall_total = 0
    f1_total = 0
    total_positives = 0
    
    sss = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=42)
    
    for train_idx, test_idx in sss.split(X_clean, y_clean):
        X_train, X_test = X_clean[train_idx], X_clean[test_idx]
        y_train, y_test = y_clean[train_idx], y_clean[test_idx]
        

        model = Pipeline([
            ('scaler', StandardScaler()),
            ('catboost', CatBoostClassifier(
                iterations=100,
                learning_rate=0.0012597598780531116,
                depth=9,
                l2_leaf_reg=4.824870476167373,
                random_strength=6.227202730166803,
                bagging_temperature=0.7148338443914826,
                loss_function='Logloss',
                eval_metric='F1',
                scale_pos_weight=scale_pos_weight_value, 
                verbose=False,                           
                random_seed=42                           
            ))
        ])
        
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        cm_total += confusion_matrix(y_test, y_pred)
        
        precision_total += precision_score(y_test, y_pred, zero_division=0)
        recall_total += recall_score(y_test, y_pred, zero_division=0)
        f1_total += f1_score(y_test, y_pred, zero_division=0)
        
        total_positives += y_test.sum()
        
        p_pos = y_test.mean()  # probability of 1 in this test set

    # Average over splits
    cm_avg = cm_total / n_splits
    precision_avg = precision_total / n_splits
    recall_avg = recall_total / n_splits
    f1_avg = f1_total / n_splits
    avg_positives = total_positives / n_splits
    
    print(f"\nAveraged confusion matrix:\n{cm_avg.round(2)}")
    print(f"Average number of positives in test set: {avg_positives:.2f}")
    print(f"Model — Precision: {precision_avg:.2f}, Recall: {recall_avg:.2f}, F1: {f1_avg:.2f}")
    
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
    
    


