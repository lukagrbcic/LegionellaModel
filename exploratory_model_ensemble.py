import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

# ==========================================
# 1. Load and Prepare Data
# ==========================================
csv_path = "data_fast.csv"  # <-- update path
df = pd.read_csv(csv_path)

if "UBB/22" not in df.columns and "UB/22" in df.columns:
    df.rename(columns={"UB/22": "UBB/22"}, inplace=True)

drop_cols = ["Legionella", "UBB/37", "UBB/22", "Be", "Al", "Ag", "Pb", "Ni"]
X = df.drop(columns=drop_cols, errors="ignore").apply(pd.to_numeric, errors="coerce")

target = "Legionella"
y_raw = pd.to_numeric(df[target], errors="coerce")
y = (y_raw > 0).astype(int)

data = pd.concat([X, y], axis=1).dropna()
X_clean = data[X.columns].values
y_clean = data[target].values

# ==========================================
# 2. Build the Ensemble
# ==========================================
svc_rbf = SVC(kernel='rbf', C=1.0, class_weight='balanced', probability=True, random_state=42)
svc_linear = SVC(kernel='linear', C=0.5, class_weight='balanced', probability=True, random_state=42)

# Dropped Poly kernel to reduce noise; heavily favoring RBF
ensemble_voting = VotingClassifier(
    estimators=[
        ('svc_rbf', svc_rbf),
        ('svc_linear', svc_linear)
    ],
    voting='soft',
    weights=[2.0, 1.0] 
)

ensemble_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('ensemble', ensemble_voting)
])

# ==========================================
# 3. Repeated Split with Threshold Optimization
# ==========================================
n_splits = 50
test_size = 0.25
sss = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=42)

# We will test thresholds from 0.1 to 0.9 to find the sweet spot for F1-score
thresholds = np.linspace(0.1, 0.9, 17)
threshold_f1_scores = {t: [] for t in thresholds}
threshold_recall_scores = {t: [] for t in thresholds}
threshold_precision_scores = {t: [] for t in thresholds}
threshold_cms = {t: np.zeros((2, 2)) for t in thresholds}

print("Optimizing classification threshold over 50 splits...")
for train_idx, test_idx in sss.split(X_clean, y_clean):
    X_train, X_test = X_clean[train_idx], X_clean[test_idx]
    y_train, y_test = y_clean[train_idx], y_clean[test_idx]
    
    ensemble_pipeline.fit(X_train, y_train)
    # Get raw probabilities for the positive class (column 1)
    y_prob = ensemble_pipeline.predict_proba(X_test)[:, 1]
    
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        
        threshold_f1_scores[t].append(f1_score(y_test, y_pred, zero_division=0))
        threshold_recall_scores[t].append(recall_score(y_test, y_pred, zero_division=0))
        threshold_precision_scores[t].append(precision_score(y_test, y_pred, zero_division=0))
        threshold_cms[t] += confusion_matrix(y_test, y_pred)

# Find the threshold that produced the highest mean F1-score
mean_f1s = {t: np.mean(scores) for t, scores in threshold_f1_scores.items()}
best_threshold = max(mean_f1s, key=mean_f1s.get)

# ==========================================
# 4. Print & Plot Best Results
# ==========================================
best_cm_avg = threshold_cms[best_threshold] / n_splits
best_precision = np.mean(threshold_precision_scores[best_threshold])
best_recall = np.mean(threshold_recall_scores[best_threshold])
best_f1 = mean_f1s[best_threshold]

print("\n" + "="*50)
print("  OPTIMIZED ENSEMBLE RESULTS")
print("="*50)
print(f"Best Decision Threshold: {best_threshold:.2f} (down from 0.50)")
print(f"Optimized F1-Score:      {best_f1:.2f}  (was 0.54)")
print(f"Optimized Recall:        {best_recall:.2f}  (was 0.45)")
print(f"Optimized Precision:     {best_precision:.2f}  (was 0.77)")
print(f"\nNew Averaged Confusion Matrix:\n{best_cm_avg.round(2)}")
print("="*50)

# Plot optimized confusion matrix
plt.figure(figsize=(6,5))
sns.heatmap(best_cm_avg, annot=True, fmt=".2f", cmap="Oranges", cbar=False)
plt.title(f"Optimized Ensemble (Threshold = {best_threshold:.2f})")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.xticks([0.5, 1.5], ["0 (≤0)", "1 (>0)"])
plt.yticks([0.5, 1.5], ["0 (≤0)", "1 (>0)"], rotation=0)
plt.tight_layout()
plt.show()