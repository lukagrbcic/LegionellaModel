import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# 1. Load data
# =========================
csv_path = "data_fast.csv"  # <-- update path
df = pd.read_csv(csv_path)

if "UBB/22" not in df.columns and "UB/22" in df.columns:
    df.rename(columns={"UB/22": "UBB/22"}, inplace=True)

targets = ["Legionella"]#, "UBB/37", "UBB/22"]
X = df.drop(columns=targets).apply(pd.to_numeric, errors="coerce")

# =========================
# 2. Repeated split config
# =========================
n_splits = 50
test_size = 0.2
threshold = 0.05  # <-- adjust this threshold from 0 to 1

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
    total_positives = 0
    
    sss = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size)
    
    for train_idx, test_idx in sss.split(X_clean, y_clean):
        X_train, X_test = X_clean[train_idx], X_clean[test_idx]
        y_train, y_test = y_clean[train_idx], y_clean[test_idx]
        
        # Train Random Forest
        model = RandomForestClassifier(
            n_estimators=500,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced"
        )
        model.fit(X_train, y_train)
        
        # Predict probabilities
        y_prob = model.predict_proba(X_test)[:, 1]  # probability of class 1
        y_pred = (y_prob >= threshold).astype(int)  # apply custom threshold
        
        # Confusion matrix
        cm_total += confusion_matrix(y_test, y_pred)
        
        # Precision, recall, F1
        precision_total += precision_score(y_test, y_pred, zero_division=0)
        recall_total += recall_score(y_test, y_pred, zero_division=0)
        f1_total += f1_score(y_test, y_pred, zero_division=0)
        
        # Average number of positives
        total_positives += y_test.sum()
    
    # Average over splits
    cm_avg = cm_total / n_splits
    precision_avg = precision_total / n_splits
    recall_avg = recall_total / n_splits
    f1_avg = f1_total / n_splits
    avg_positives = total_positives / n_splits
    
    print(f"\nAveraged confusion matrix (threshold={threshold}):\n{cm_avg.round(2)}")
    print(f"Average number of positives in test set: {avg_positives:.2f}")
    print(f"Model — Precision: {precision_avg:.2f}, Recall: {recall_avg:.2f}, F1: {f1_avg:.2f}")
    
    # Plot averaged confusion matrix
    plt.figure(figsize=(6,5))
    sns.heatmap(cm_avg, annot=True, fmt=".2f", cmap="Greens", cbar=False)
    plt.title(f"{target} — Avg Confusion Matrix (threshold={threshold})")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks([0.5,1.5], ["0 (≤0)","1 (>0)"])
    plt.yticks([0.5,1.5], ["0 (≤0)","1 (>0)"], rotation=0)
    plt.tight_layout()
    plt.show()
