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
    # --- RBF SVC Hyperparameters ---
    rbf_C = trial.suggest_float('rbf_C', 1e-2, 1e2, log=True)
    rbf_gamma = trial.suggest_categorical('rbf_gamma', ['scale', 'auto'])
    
    # --- Linear SVC Hyperparameters ---
    linear_C = trial.suggest_float('linear_C', 1e-3, 1e1, log=True)
    
    # --- Ensemble Voting Weights ---
    # This lets Optuna decide how much to trust RBF vs. Linear
    weight_rbf = trial.suggest_float('weight_rbf', 0.5, 3.0)
    weight_linear = trial.suggest_float('weight_linear', 0.1, 2.0)
    
    # Reconstruct the Ensemble with Trial Parameters
    svc_rbf = SVC(
        kernel='rbf', 
        C=rbf_C, 
        gamma=rbf_gamma, 
        class_weight='balanced', 
        probability=True, 
        random_state=42
    )
    svc_linear = SVC(
        kernel='linear', 
        C=linear_C, 
        class_weight='balanced', 
        probability=True, 
        random_state=42
    )
    
    ensemble_voting = VotingClassifier(
        estimators=[
            ('svc_rbf', svc_rbf),
            ('svc_linear', svc_linear)
        ],
        voting='soft',
        weights=[weight_rbf, weight_linear]
    )
    
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('ensemble', ensemble_voting)
    ])
    
    # Setup split evaluation (using 15 splits for faster tuning)
    n_splits = 15
    test_size = 0.25
    sss = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=42)
    
    # To store test probabilities and true labels across all validation folds
    all_y_test = []
    all_y_prob = []
    
    for train_idx, test_idx in sss.split(X_clean, y_clean):
        X_train, X_test = X_clean[train_idx], X_clean[test_idx]
        y_train, y_test = y_clean[train_idx], y_clean[test_idx]
        
        model.fit(X_train, y_train)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        all_y_test.append(y_test)
        all_y_prob.append(y_prob)
        
    # --- Inner Loop: Threshold Optimization ---
    # For this specific model configuration, find the threshold that yields the best overall F1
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
            
    # We return the best F1 score achieved by any threshold for this configuration
    return best_f1_for_trial

# ==========================================
# 3. Run the Optimization
# ==========================================
if __name__ == "__main__":
    study = optuna.create_study(direction="maximize")
    
    # 50 trials will thoroughly search the continuous weight space and model parameters
    study.optimize(objective, n_trials=1000)
    
    print("\n" + "="*40)
    print("  OPTIMIZATION COMPLETE")
    print("="*40)
    print(f"Best Target Mean F1-Score: {study.best_value:.4f}")
    print("\nBest Hyperparameters:")
    for param, value in sorted(study.best_params.items()):
        if isinstance(value, float):
            print(f"  -> {param}: {value:.4f}")
        else:
            print(f"  -> {param}: {value}")
    print("="*40)