import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import f1_score

# MAPIE modern imports
from mapie.classification import SplitConformalClassifier
from mapie.metrics.classification import (
    classification_coverage_score,
    classification_mean_width_score,
)
# =========================
# 1. Load and Prep Data
# =========================
csv_path = "data_fast.csv" 
df = pd.read_csv(csv_path)

# Standardize column names and targets
if "UB/22" in df.columns: df.rename(columns={"UB/22": "UBB/22"}, inplace=True)
targets = ["Legionella", "UBB/37", "UBB/22"]
all_to_drop = targets + ["Be", "Al", "Ag", "Pb", "Ni"]

X = df.drop(columns=all_to_drop).apply(pd.to_numeric, errors="coerce")
y = (pd.to_numeric(df['Legionella'], errors="coerce") > 0).astype(int)

data = pd.concat([X, y], axis=1).dropna()
X_clean = data[X.columns].values
y_clean = data['Legionella'].values

# =========================
# 2. Split for Conformalization
# =========================
# We need three sets: Train (fit), Calib (find quantiles), Test (evaluate)
X_train, X_rest, y_train, y_rest = train_test_split(X_clean, y_clean, test_size=0.4, stratify=y_clean)
X_calib, X_test, y_calib, y_test = train_test_split(X_rest, y_rest, test_size=0.5, stratify=y_rest)

# =========================
# 3. Build & Calibrate SVC
# =========================
# Conformal prediction works best on calibrated scores
base_svc = Pipeline([
    ('scaler', StandardScaler()),
    ('svc', SVC(kernel='rbf', probability=True, class_weight='balanced', C=1))
])

# Calibrate the SVC probabilities first
calibrated_svc = CalibratedClassifierCV(estimator=base_svc, method="sigmoid", cv=3)
calibrated_svc.fit(X_train, y_train)

# =========================
# 4. Mapie Conformalization
# =========================
alpha = 0.1  # 90% Confidence
mapie_score = SplitConformalClassifier(estimator=calibrated_svc, method="lac", cv="prefit")
mapie_score.fit(X_calib, y_calib)

# Get predictions and sets
y_pred, y_set = mapie_score.predict(X_test, alpha=alpha)
y_set = y_set[:, :, 0] # Extract the 2D boolean mask

# =========================
# 5. Evaluation & Interpretation
# =========================
coverage = classification_coverage_score(y_test, y_set)
width = classification_mean_width_score(y_set)
f1 = f1_score(y_test, y_pred)

print(f"--- Legionella Uncertainty Analysis (Target Confidence: {1-alpha:.2f}) ---")
print(f"Model F1 Score: {f1:.2f}")
print(f"Empirical Coverage: {coverage:.2f}")
print(f"Average Set Width: {width:.2f}")

# Identify Ambiguous Samples
ambiguous_mask = y_set.sum(axis=1) > 1
print(f"Number of samples where model is UNCERTAIN (Set size 2): {ambiguous_mask.sum()}")

# Visualizing Set Sizes
plt.figure(figsize=(8, 5))
set_sizes = y_set.sum(axis=1)
sns.countplot(x=set_sizes, palette="magma")
plt.title(f"Prediction Set Sizes at {int((1-alpha)*100)}% Confidence")
plt.xlabel("Number of Labels (1=Certain, 2=Ambiguous)")
plt.ylabel("Sample Count")
plt.show()