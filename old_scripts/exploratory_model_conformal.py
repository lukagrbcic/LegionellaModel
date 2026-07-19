import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# 1. IMPORT THE NEW v1+ CONFORMAL CLASSIFIER
from mapie.classification import SplitConformalClassifier
from mapie.metrics.classification import classification_coverage_score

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
# 2. Three-way Split (Train, Calibrate, Test)
# ==========================================
X_train_cal, X_test, y_train_cal, y_test = train_test_split(
    X_clean, y_clean, test_size=0.20, random_state=42, stratify=y_clean
)

X_train, X_cal, y_train, y_cal = train_test_split(
    X_train_cal, y_train_cal, test_size=0.25, random_state=42, stratify=y_train_cal
)

# ==========================================
# 3. Fit the Base SVC Pipeline
# ==========================================
base_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('svc', SVC(
        kernel='rbf',
        C=1.0,                    # Use your optimized hyperparameters here
        class_weight='balanced',
        probability=True,         # Required for LAC/Score-based conformal prediction
        random_state=42
    ))
])

# Standard model training on train split
base_pipeline.fit(X_train, y_train)

# ==========================================
# 4. Conformalization (Calibration)
# ==========================================
# Define confidence level (1 - alpha)
confidence_level = 0.95 

# We instantiate SplitConformalClassifier pointing to our pre-fitted pipeline
mapie_clf = SplitConformalClassifier(
    estimator=base_pipeline, 
    confidence_level=confidence_level, 
    prefit=True,
    conformity_score="lac"     # Least Ambiguous Classifier (equivalent to 'score')
)

# Calibrate conformity scores using the unseen calibration set
mapie_clf.conformalize(X_cal, y_cal)

# ==========================================
# 5. Predict both Labels and Sets
# ==========================================
# predict_set returns:
#   - y_pred: Point predictions (shape: n_samples,)
#   - y_ps: Boolean prediction sets (shape: n_samples, n_classes, n_confidence_levels)
y_pred, y_ps = mapie_clf.predict_set(X_test)

# Squeeze/extract the boolean prediction set for our single confidence level
prediction_sets = y_ps[:, :, 0]

# ==========================================
# 6. Print Results
# ==========================================
print("\n" + "="*60)
print(f"CONFORMAL PREDICTION RESULTS (Confidence Level: {confidence_level*100:.1f}%)")
print("="*60)

results = []
for i in range(min(10, len(X_test))):  # Print first 10 test predictions
    true_label = y_test[i]
    pred_label = y_pred[i]
    
    # Extract which classes are included in the conformal set
    included_classes = [cls for cls, included in enumerate(prediction_sets[i]) if included]
    
    if len(included_classes) == 1:
        status = "Highly Confident"
    elif len(included_classes) > 1:
        status = "Uncertain (Ambiguous)"
    else:
        status = "Extremely Uncertain (Empty)"
        
    results.append({
        "Index": i,
        "True": true_label,
        "Prediction": pred_label,
        "Conformal Set": included_classes,
        "Status": status
    })

df_results = pd.DataFrame(results)
print(df_results.to_string(index=False))

# Calculate empirical coverage using MAPIE's official metric scorer
coverage = classification_coverage_score(y_test, y_ps)

print("\n" + "-"*60)
print(f"Theoretical Guaranteed Coverage: >= {confidence_level * 100:.1f}%")
print(f"Empirical Test Set Coverage:     {coverage[0] * 100:.2f}%")
print(f"Average Prediction Set Size:    {prediction_sets.sum(axis=1).mean():.2f}")
print("-"*60)