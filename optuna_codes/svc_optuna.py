import pandas as pd
import numpy as np
import optuna

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score

# Silence Optuna's verbose output if you want a cleaner console
# optuna.logging.set_verbosity(optuna.logging.WARNING)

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

# ==========================================
# 2. Define the Optuna Objective Function
# ==========================================
def objective(trial):
    # Define the search space for SVC hyperparameters
    # Log-uniform distribution is ideal for C and gamma as they vary by orders of magnitude
    C = trial.suggest_float('svc__C', 1e-3, 1e3, log=True)
    gamma = trial.suggest_categorical('svc__gamma', ['scale', 'auto']) 
    # Optional: If you want to search float values for gamma instead, uncomment below:
    # gamma = trial.suggest_float('svc__gamma', 1e-4, 1e1, log=True)
    
    kernel = trial.suggest_categorical('svc__kernel', ['rbf', 'linear', 'sigmoid'])
    
    # Recreate the pipeline template with Optuna's suggested parameters
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('svc', SVC(
            C=C,
            kernel=kernel,
            gamma=gamma,
            class_weight='balanced',
            probability=True,
            random_state=42 # fixed seed inside SVC for reproducibility per split
        ))
    ])
    
    # Setup your repeated split config
    n_splits = 15  # Pro-Tip: Lowering this from 50 to 10 or 15 during tuning speeds up Optuna significantly!
    test_size = 0.25
    
    # We will use a fixed random state for the splits so every trial is evaluated on the exact same folds
    sss = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=42)
    
    f1_scores = []
    
    for train_idx, test_idx in sss.split(X_clean, y_clean):
        X_train, X_test = X_clean[train_idx], X_clean[test_idx]
        y_train, y_test = y_clean[train_idx], y_clean[test_idx]
        
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        # Calculate F1 for this split
        score = f1_score(y_test, y_pred, zero_division=0)
        f1_scores.append(score)
        
    # We return the mean F1 score across all repeated splits to Optuna
    return np.mean(f1_scores)

# ==========================================
# 3. Run the Optimization
# ==========================================
if __name__ == "__main__":
    # Create an Optuna study. We want to MAXIMIZE the mean F1 score.
    study = optuna.create_study(direction="maximize")
    
    # Run the optimization for a specified number of trials
    # Adjust n_trials based on how much time you have (50-100 is usually a great start)
    study.optimize(objective, n_trials=1000)
    
    # Output results
    print("\n" + "="*40)
    print("  OPTIMIZATION COMPLETE")
    print("="*40)
    print(f"Best Mean F1-Score: {study.best_value:.4f}")
    print("Best Hyperparameters:")
    for param, value in study.best_params.items():
        print(f"  -> {param}: {value}")