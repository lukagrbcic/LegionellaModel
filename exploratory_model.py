import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
import shap
# =========================
# 1. Load data
# =========================
csv_path = "data.csv"  # <-- update path
df = pd.read_csv(csv_path)

if "UBB/22" not in df.columns and "UB/22" in df.columns:
    df.rename(columns={"UB/22": "UBB/22"}, inplace=True)

targets = ["Legionella", "UBB/37", "UBB/22"]
X = df.drop(columns=targets).apply(pd.to_numeric, errors="coerce")

# =========================
# 2. Repeated split config
# =========================
n_splits = 50
test_size = 0.4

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
        model = RandomForestClassifier(
            n_estimators=500,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced",
            #random_state=42
        )
        model.fit(X_train, y_train)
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



for target in targets:
    print(f"\nTop features for {target}")

    # Binary target
    y = (pd.to_numeric(df[target], errors="coerce") > 0).astype(int)

    # Drop rows with NaNs
    data = pd.concat([X, y], axis=1).dropna()
    X_clean = data[X.columns]
    y_clean = data[target]

    # Train Random Forest
    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42
    )
    model.fit(X_clean, y_clean)

    # SHAP explainer
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_clean)

    # For binary classification, shap_values is a list [class0, class1]
    if isinstance(shap_values, list):
        shap_class1 = shap_values[1]  # class 1
    else:
        shap_class1 = shap_values

    # Make sure shap_class1 is 2D: samples x features
    shap_class1 = np.array(shap_class1)
    if shap_class1.ndim != 2:
        shap_class1 = shap_class1.reshape(len(X_clean), -1)

    # Compute mean absolute SHAP per feature
    mean_abs_shap = np.mean(np.abs(shap_class1), axis=0)

    # Create a DataFrame
    shap_df = pd.DataFrame({
        "feature": X_clean.columns,
        "mean_abs_shap": mean_abs_shap
    })

    # Sort and pick top N
    top_n = 10
    top_features = shap_df.sort_values(by="mean_abs_shap", ascending=True).tail(top_n)

    # Plot horizontal bar chart
    plt.figure(figsize=(7,5))
    plt.barh(top_features["feature"], top_features["mean_abs_shap"], color="teal")
    plt.xlabel("Mean |SHAP value|")
    plt.title(f"Top {top_n} features for {target}")
    plt.tight_layout()
    plt.show()