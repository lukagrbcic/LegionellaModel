import pandas as pd
import numpy as np
import optuna

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score
from catboost import CatBoostClassifier

# Silence CatBoost's verbose training output to prevent flooding the console
# (We only want to see Optuna's progress)
import logging
logging.getLogger('catboost').setLevel(logging.ERROR)

# ==========================================
# 1. Load and Prepare Data (Once, Globally)
# ==========================================
csv_path = "../data_fast.csv"  # <-- update path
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

# We need to calculate the imbalance ratio for CatBoost's auto_class_weights
# (CatBoost handles class imbalance beautifully via scale_pos_weight or auto_class_weights)
num_negatives = np.sum(y_clean == 0)
num_positives = np.sum(y_clean == 1)
scale_pos_weight_value = num_negatives / max(1, num_positives)

# ==========================================
# 2. Define the Optuna Objective Function
# ==========================================
def objective(trial):
    # ---------------------------------------------------------
    # HYPERPARAMETER SEARCH SPACE (Modify these ranges as needed!)
    # ---------------------------------------------------------
    params = {
        # 1. Number of trees (iterations). More trees = potential overfitting, fewer = underfitting.
        'iterations': trial.suggest_int('iterations', 100, 1000, step=100),
        
        # 2. Learning rate. Step size shrinkage used to prevent overfitting.
        'learning_rate': trial.suggest_float('learning_rate', 1e-3, 0.3, log=True),
        
        # 3. Depth of the trees. Standard is 6. Higher is more complex, lower is faster/simpler.
        'depth': trial.suggest_int('depth', 4, 10),
        
        # 4. L2 regularization coefficient. Higher values = stronger regularization.
        'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1e-1, 10.0, log=True),
        
        # 5. Random strength. Score woodiness modifier to reduce overfitting.
        'random_strength': trial.suggest_float('random_strength', 1e-9, 10.0, log=True),
        
        # 6. Bagging temperature. Controls bootstrap intensity (Bayesian bootstrap).
        'bagging_temperature': trial.suggest_float('bagging_temperature', 0.0, 1.0),
        
        # --- FIXED PARAMETERS ---
        'loss_function': 'Logloss',
        'eval_metric': 'F1',
        # Handles minority class balancing (akin to class_weight='balanced')
        'scale_pos_weight': scale_pos_weight_value, 
        'verbose': False,           # Keeps console output clean
        'random_seed': 42
    }
    
    # Recreate the pipeline template with CatBoost
    # Note: Standardizing features isn't strictly required for decision trees, 
    # but we keep it here to match your exact pipeline architecture.
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('catboost', CatBoostClassifier(**params))
    ])
    
    # Setup repeated split config
    n_splits = 15  
    test_size = 0.25
    
    sss = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=42)
    f1_scores = []
    
    for train_idx, test_idx in sss.split(X_clean, y_clean):
        X_train, X_test = X_clean[train_idx], X_clean[test_idx]
        y_train, y_test = y_clean[train_idx], y_clean[test_idx]
        
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        score = f1_score(y_test, y_pred, zero_division=0)
        f1_scores.append(score)
        
    return np.mean(f1_scores)

# ==========================================
# 3. Run the Optimization
# ==========================================
if __name__ == "__main__":
    study = optuna.create_study(direction="maximize")
    
    # Run the optimization. CatBoost runs on CPU by default but is very fast.
    # Adjust n_trials depending on your hardware (30 to 50 is a great start)
    study.optimize(objective, n_trials=1000)
    
    # Output results
    print("\n" + "="*40)
    print("  OPTIMIZATION COMPLETE")
    print("="*40)
    print(f"Best Mean F1-Score: {study.best_value:.4f}")
    print("Best Hyperparameters:")
    for param, value in sorted(study.best_params.items()):
        print(f"  -> {param}: {value}")