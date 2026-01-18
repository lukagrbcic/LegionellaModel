import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split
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

targets = ["Legionella", "UBB/37", "UBB/22"]
X = df.drop(columns=targets).apply(pd.to_numeric, errors="coerce")

# =========================
# 2. Repeated split + Conformal Prediction config
# =========================
n_splits = 50
test_size = 0.3
confidence = 0.9  # desired coverage for conformal prediction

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
        X_trainval, X_test = X_clean[train_idx], X_clean[test_idx]
        y_trainval, y_test = y_clean[train_idx], y_clean[test_idx]
        
        # Split train into proper training and calibration for ICP
        X_train, X_calib, y_train, y_calib = train_test_split(
            X_trainval, y_trainval, test_size=0.2, stratify=y_trainval
        )
        
        # Train Random Forest
        model = RandomForestClassifier(
            n_estimators=500,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced"
        )
        model.fit(X_train, y_train)
        
        # =========================
        # 3. Conformal Prediction
        # =========================
        # Nonconformity score: 1 - predicted probability of true class
        calib_probs = model.predict_proba(X_calib)
        calib_scores = 1 - np.array([calib_probs[i, y_calib[i]] for i in range(len(y_calib))])
        
        # Predict test probabilities
        test_probs = model.predict_proba(X_test)
        n_test = X_test.shape[0]
        y_pred_cp = []
        
        for i in range(n_test):
            pvals = []
            for c in [0, 1]:
                score = 1 - test_probs[i, c]
                # p-value = fraction of calibration scores >= this score
                pval = (np.sum(calib_scores >= score) + 1) / (len(calib_scores) + 1)
                pvals.append(pval)
            # Prediction set: classes with pval > 1 - confidence
            pred_set = [cls for cls, pv in enumerate(pvals) if pv > 1 - confidence]
            # For confusion matrix: assign class 1 if in prediction set, else 0
            y_pred_cp.append(1 if 1 in pred_set else 0)
        
        # Confusion matrix
        cm_total += confusion_matrix(y_test, y_pred_cp)
        
        # Precision, recall, F1
        precision_total += precision_score(y_test, y_pred_cp, zero_division=0)
        recall_total += recall_score(y_test, y_pred_cp, zero_division=0)
        f1_total += f1_score(y_test, y_pred_cp, zero_division=0)
        
        # Average number of positives
        total_positives += y_test.sum()
    
    # Average over splits
    cm_avg = cm_total / n_splits
    precision_avg = precision_total / n_splits
    recall_avg = recall_total / n_splits
    f1_avg = f1_total / n_splits
    avg_positives = total_positives / n_splits
    
    print(f"\nAveraged confusion matrix (Conformal Prediction):\n{cm_avg.round(2)}")
    print(f"Average number of positives in test set: {avg_positives:.2f}")
    print(f"Model — Precision: {precision_avg:.2f}, Recall: {recall_avg:.2f}, F1: {f1_avg:.2f}")
    
    # Plot averaged confusion matrix
    plt.figure(figsize=(6,5))
    sns.heatmap(cm_avg, annot=True, fmt=".2f", cmap="Blues", cbar=False)
    plt.title(f"{target} — Averaged Confusion Matrix (CP)")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks([0.5,1.5], ["0 (≤0)","1 (>0)"])
    plt.yticks([0.5,1.5], ["0 (≤0)","1 (>0)"], rotation=0)
    plt.tight_layout()
    plt.show()
