import pandas as pd
import numpy as np
import optuna

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score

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
    # 1. Choose solver
    solver = trial.suggest_categorical('lr__solver', ['lbfgs', 'liblinear', 'saga'])
    
    # 2. Suggest penalties using UNIQUE parameter names to avoid dynamic value spaces
    if solver == 'saga':
        penalty = trial.suggest_categorical('lr__penalty_saga', ['l1', 'l2', 'elasticnet'])
    elif solver == 'liblinear':
        penalty = trial.suggest_categorical('lr__penalty_liblinear', ['l1', 'l2'])
    else:  # lbfgs
        penalty = 'l2'  # Default and only standard choice, no suggestion needed
        
    # 3. Handle elasticnet mixing parameter ratio
    if penalty == 'elasticnet':
        l1_ratio = trial.suggest_float('lr__l1_ratio', 0.0, 1.0)
    else:
        l1_ratio = None
        
    # 4. Strength of regularization
    C = trial.suggest_float('lr__C', 1e-4, 1e2, log=True)
    
    # Recreate the pipeline template
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('lr', LogisticRegression(
            solver=solver,
            penalty=penalty,
            C=C,
            l1_ratio=l1_ratio,
            class_weight='imbalanced',
            max_iter=1000,
            random_state=42
        ))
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
    study.optimize(objective, n_trials=1000)
    
    # Output results
    print("\n" + "="*40)
    print("  OPTIMIZATION COMPLETE")
    print("="*40)
    print(f"Best Mean F1-Score: {study.best_value:.4f}")
    print("Best Hyperparameters:")
    
    # Clean up the output so it reads nicely
    best_params = study.best_params.copy()
    
    # Consolidate the conditional penalty back into a single readable 'penalty' key
    if 'lr__penalty_saga' in best_params:
        best_params['lr__penalty'] = best_params.pop('lr__penalty_saga')
    elif 'lr__penalty_liblinear' in best_params:
        best_params['lr__penalty'] = best_params.pop('lr__penalty_liblinear')
    else:
        best_params['lr__penalty'] = 'l2'
        
    for param, value in sorted(best_params.items()):
        print(f"  -> {param}: {value}")