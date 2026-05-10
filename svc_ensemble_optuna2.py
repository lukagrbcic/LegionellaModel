import pandas as pd
import numpy as np
import optuna

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import f1_score

# Silence Optuna verbose logging for a cleaner console
# optuna.logging.set_verbosity(optuna.logging.WARNING)

# ==========================================
# 1. Load and Prepare Data (Once, Globally)
# ==========================================
csv_path = "data_fast.csv"  # <-- update path
df = pd.read_csv(csv_path)

if "UBB/22" not in df.columns and "UB/22" in df.columns:
    df.rename(columns={"UB/22": "UBB/22"}, inplace=True)

drop_cols = ["Legionella", "UBB/37", "UBB/22", "Be", "Al", "Ag", "Pb", "Ni"]
X = df.drop(columns=drop_cols, errors="ignore").apply(pd.to_numeric, errors="coerce")

# Target processing
target = "Legionella"
y_raw = pd.to_numeric(df[target], errors="coerce")
y = (y_raw > 0).astype(int)

# Clean missing data
data = pd.concat([X, y], axis=1).dropna()
X_clean = data[X.columns].values
y_clean = data[target].values

# ==========================================
# 2. Define the Optuna Objective Function
# ==========================================
def objective(trial):
    # --- 1. Decide which members to include in the ensemble ---
    # Replaced suggest_bool with suggest_categorical for backward compatibility
    include_rbf = trial.suggest_categorical('include_rbf', [True, False])
    include_linear = trial.suggest_categorical('include_linear', [True, False])
    include_poly = trial.suggest_categorical('include_poly', [True, False])
    include_sigmoid = trial.suggest_categorical('include_sigmoid', [True, False])
    
    # Force at least one model to be selected to prevent empty ensembles
    if not (include_rbf or include_linear or include_poly or include_sigmoid):
        include_rbf = True 
    
    estimators = []
    weights = []
    
    # --- 2. Dynamically build the ensemble & tune active members ---
    if include_rbf:
        rbf_C = trial.suggest_float('rbf_C', 1e-2, 1e2, log=True)
        rbf_gamma = trial.suggest_categorical('rbf_gamma', ['scale', 'auto'])
        weight_rbf = trial.suggest_float('weight_rbf', 0.1, 3.0)
        
        svc_rbf = SVC(kernel='rbf', C=rbf_C, gamma=rbf_gamma, class_weight='balanced', probability=True, random_state=42)
        estimators.append(('svc_rbf', svc_rbf))
        weights.append(weight_rbf)
        
    if include_linear:
        linear_C = trial.suggest_float('linear_C', 1e-3, 1e1, log=True)
        weight_linear = trial.suggest_float('weight_linear', 0.1, 3.0)
        
        svc_linear = SVC(kernel='linear', C=linear_C, class_weight='balanced', probability=True, random_state=42)
        estimators.append(('svc_linear', svc_linear))
        weights.append(weight_linear)
        
    if include_poly:
        poly_C = trial.suggest_float('poly_C', 1e-2, 1e1, log=True)
        poly_degree = trial.suggest_int('poly_degree', 2, 4)
        weight_poly = trial.suggest_float('weight_poly', 0.1, 3.0)
        
        svc_poly = SVC(kernel='poly', degree=poly_degree, C=poly_C, class_weight='balanced', probability=True, random_state=42)
        estimators.append(('svc_poly', svc_poly))
        weights.append(weight_poly)
        
    if include_sigmoid:
        sigmoid_C = trial.suggest_float('sigmoid_C', 1e-3, 1e1, log=True)
        weight_sigmoid = trial.suggest_float('weight_sigmoid', 0.1, 3.0)
        
        svc_sigmoid = SVC(kernel='sigmoid', C=sigmoid_C, class_weight='balanced', probability=True, random_state=42)
        estimators.append(('svc_sigmoid', svc_sigmoid))
        weights.append(weight_sigmoid)

    # --- 3. Assemble pipeline ---
    if len(estimators) == 1:
        model = Pipeline([
            ('scaler', StandardScaler()),
            ('model', estimators[0][1])
        ])
    else:
        ensemble_voting = VotingClassifier(
            estimators=estimators,
            voting='soft',
            weights=weights
        )
        model = Pipeline([
            ('scaler', StandardScaler()),
            ('ensemble', ensemble_voting)
        ])
    
    # Setup split evaluation (15 splits)
    n_splits = 15
    test_size = 0.25
    sss = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=42)
    
    all_y_test = []
    all_y_prob = []
    
    for train_idx, test_idx in sss.split(X_clean, y_clean):
        X_train, X_test = X_clean[train_idx], X_clean[test_idx]
        y_train, y_test = y_clean[train_idx], y_clean[test_idx]
        
        model.fit(X_train, y_train)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        all_y_test.append(y_test)
        all_y_prob.append(y_prob)
        
    # --- 4. Inner Loop: Threshold Optimization ---
    thresholds = np.linspace(0.1, 0.9, 17)
    best_f1_for_trial = 0.0
    
    for t in thresholds:
        fold_f1_scores = []
        for y_test_fold, y_prob_fold in zip(all_y_test, all_y_prob):
            y_pred = (y_prob_fold >= t).astype(int)
            fold_f1_scores.append(f1_score(y_test_fold, y_pred, zero_division=0))
            
        mean_fold_f1 = np.mean(fold_f1_scores)
        if mean_fold_f1 > best_f1_for_trial:
            best_f1_for_trial = mean_fold_f1
            
    return best_f1_for_trial

# ==========================================
# 3. Run the Optimization
# ==========================================
if __name__ == "__main__":
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=1000)
    
    print("\n" + "="*40)
    print("  OPTIMIZATION COMPLETE")
    print("="*40)
    print(f"Best Target Mean F1-Score: {study.best_value:.4f}")
    print("\nBest Dynamic Configuration:")
    
    # Print chosen models
    print("\nSelected Ensemble Members:")
    for key in ['include_rbf', 'include_linear', 'include_poly', 'include_sigmoid']:
        val = study.best_params.get(key, False)
        print(f"  -> {key}: {val}")
        
    print("\nOptimized Hyperparameters:")
    for param, value in sorted(study.best_params.items()):
        if not param.startswith('include_'):
            if isinstance(value, float):
                print(f"  -> {param}: {value:.4f}")
            else:
                print(f"  -> {param}: {value}")
    print("="*40)