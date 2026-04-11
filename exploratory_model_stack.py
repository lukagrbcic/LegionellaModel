import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# 1. Setup & Data Loading
# =========================
csv_path = "data_fast.csv"
df = pd.read_csv(csv_path)

target = "Legionella"
all_to_drop = [target, "UBB/37", "UBB/22", "Be", "Al", "Ag", "Pb", "Ni"]

y = (pd.to_numeric(df[target], errors="coerce") > 0).astype(int)
X = df.drop(columns=all_to_drop).apply(pd.to_numeric, errors="coerce")

# Clean and align
data = pd.concat([X, y], axis=1).dropna()
X_clean = data[X.columns].values
y_clean = data[target].values

# =========================
# 2. The Multi-SVC Stack
# =========================

# Helper to make scaled SVC pipelines quickly
def make_svc_pipe(kernel='rbf', C=1.0, gamma='scale'):
    return Pipeline([
        ('scaler', StandardScaler()),
        ('svc', SVC(kernel=kernel, C=C, gamma=gamma, probability=True, class_weight='balanced'))
    ])

# Define the ensemble members
estimators = [
    ('svc_rbf_robust', make_svc_pipe(kernel='rbf', C=0.5)),   # Generalizes well
    ('svc_rbf_complex', make_svc_pipe(kernel='rbf', C=5.0)),  # Captures fine details
    ('svc_linear', make_svc_pipe(kernel='linear', C=1.0)),    # Catches linear trends
    ('svc_poly', make_svc_pipe(kernel='poly', C=1.0))         # Captures polynomial interactions
]

# Meta-model learns which of the 4 SVCs is most reliable
stacking_model = StackingClassifier(
    estimators=estimators,
    final_estimator=LogisticRegression(class_weight='balanced'),
    cv=5, 
    n_jobs=-1 # Uses all CPU cores for speed
)

# =========================
# 3. Repeated Evaluation
# =========================
n_splits = 50
sss = StratifiedShuffleSplit(n_splits=n_splits, test_size=0.25)

prec_list, rec_list, f1_list = [], [], []
cm_total = np.zeros((2, 2))

print(f"Evaluating Multi-SVC Stack (n={n_splits})...")

for train_idx, test_idx in sss.split(X_clean, y_clean):
    X_train, X_test = X_clean[train_idx], X_clean[test_idx]
    y_train, y_test = y_clean[train_idx], y_clean[test_idx]
    
    stacking_model.fit(X_train, y_train)
    y_pred = stacking_model.predict(X_test)
    
    cm_total += confusion_matrix(y_test, y_pred)
    prec_list.append(precision_score(y_test, y_pred, zero_division=0))
    rec_list.append(recall_score(y_test, y_pred, zero_division=0))
    f1_list.append(f1_score(y_test, y_pred, zero_division=0))

# =========================
# 4. Results
# =========================
print(f"\n--- Final Multi-SVC Stack Results ---")
print(f"Avg Precision: {np.mean(prec_list):.3f}")
print(f"Avg Recall:    {np.mean(rec_list):.3f}")
print(f"Avg F1-Score:  {np.mean(f1_list):.3f}")

plt.figure(figsize=(6,5))
sns.heatmap(cm_total/n_splits, annot=True, fmt=".2f", cmap="YlGnBu")
plt.title("Multi-SVC Stacking Performance")
plt.ylabel("True Label")
plt.xlabel("Predicted Label")
plt.show()