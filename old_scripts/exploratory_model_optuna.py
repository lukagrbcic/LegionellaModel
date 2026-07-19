import pandas as pd
import numpy as np
import optuna
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, Matern, RationalQuadratic, ConstantKernel as C
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
from sklearn.svm import SVC
# --- Data Loading (Standard Cleanup) ---
csv_path = "data_fast.csv"
df = pd.read_csv(csv_path)
y = (pd.to_numeric(df["Legionella"], errors="coerce") > 0).astype(int)
X = df.drop(columns=["Legionella", "UBB/37", "UBB/22", "Be", "Al", "Ag", "Pb", "Ni"]).apply(pd.to_numeric, errors="coerce")
data = pd.concat([X, y], axis=1).dropna()
X_clean, y_clean = data[X.columns], data["Legionella"]

def objective(trial):
    # Define the search space
    svc_c = trial.suggest_float("svc_c", 1e-3, 100, log=True)
    svc_gamma = trial.suggest_categorical("svc_gamma", ["scale", "auto"])
    svc_kernel = trial.suggest_categorical("svc_kernel", ["rbf", "poly", "sigmoid"])
    
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('svc', SVC(C=svc_c, kernel=svc_kernel, gamma=svc_gamma, class_weight='balanced'))
    ])
    
    # Use Cross-Validation to evaluate the trial
    # We use F1 or balanced_accuracy because Legionella is often imbalanced
    score = cross_val_score(model, X_clean, y_clean, n_jobs=-1, cv=5, scoring='f1').mean()
    return score

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=50)

print("\n--- SVC Optimization Results ---")
print(f"Best F1 Score: {study.best_value:.4f}")
print(f"Best Params: {study.best_params}")

def objective_gp(trial):
    # Choose a kernel type
    kernel_type = trial.suggest_categorical("kernel", ["RBF", "Matern", "RatQuad"])
    length_scale = trial.suggest_float("length_scale", 1e-2, 1e2, log=True)
    
    if kernel_type == "RBF":
        kernel = RBF(length_scale=length_scale)
    elif kernel_type == "Matern":
        kernel = Matern(length_scale=length_scale, nu=trial.suggest_categorical("nu", [0.5, 1.5, 2.5]))
    else: # RationalQuadratic
        kernel = RationalQuadratic(length_scale=length_scale, alpha=trial.suggest_float("alpha", 0.1, 10.0))

    model = Pipeline([
        ('scaler', StandardScaler()),
        ('gp', GaussianProcessClassifier(kernel=kernel, n_jobs=-1, multi_class='one_vs_rest'))
    ])
    
    # Using 'f1' as the metric for optimization
    score = cross_val_score(model, X_clean, y_clean, cv=5, scoring='f1').mean()
    return score

study_gp = optuna.create_study(direction="maximize")
study_gp.optimize(objective_gp, n_trials=30)

print("\n--- Gaussian Process Optimization Results ---")
print(f"Best F1 Score: {study_gp.best_value:.4f}")
print(f"Best Params: {study_gp.best_params}")

from sklearn.linear_model import LogisticRegression

def objective_lr(trial):
    # Parameter Search Space
    # l1 (Lasso) is great because it can set useless chemical features to zero
    penalty = trial.suggest_categorical("penalty", ["l1", "l2"])
    C_reg = trial.suggest_float("C", 1e-4, 10.0, log=True)
    
    # 'liblinear' is the best solver for small datasets
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('lr', LogisticRegression(
            C=C_reg, 
            penalty=penalty, 
            solver='liblinear', 
            class_weight='balanced'
        ))
    ])
    
    score = cross_val_score(model, X_clean, y_clean, cv=5, scoring='f1').mean()
    return score

study_lr = optuna.create_study(direction="maximize")
study_lr.optimize(objective_lr, n_trials=30)

print("\n--- Logistic Regression Optimization Results ---")
print(f"Best F1 Score: {study_lr.best_value:.4f}")
print(f"Best Params: {study_lr.best_params}")