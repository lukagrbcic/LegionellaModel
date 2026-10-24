import numpy as np
import pandas as pd

# ==========================================
# 1. Load and Prepare Data
# ==========================================
csv_path = "data_fast.csv"  # <-- update path
df = pd.read_csv(csv_path)

if "UBB/22" not in df.columns and "UB/22" in df.columns:
    df.rename(columns={"UB/22": "UBB/22"}, inplace=True)

drop_cols = ["Legionella", "UBB/37", "UBB/22", "Be", "Al", "Ag", "Pb", "Ni"]
X = df.drop(columns=drop_cols, errors="ignore").apply(pd.to_numeric, errors="coerce")
print(f"X shape (before dropping NaNs): {np.shape(X)}")

target = "Legionella"
y_raw = pd.to_numeric(df[target], errors="coerce")
y = (y_raw > 0).astype(int)

# ==========================================
# 2. Diagnose which rows/columns are causing drops
# ==========================================
combined = pd.concat([X, y.rename(target)], axis=1)

# Boolean mask of missing values, same shape as combined
na_mask = combined.isna()

# Rows that will be dropped
rows_with_na = na_mask.any(axis=1)
print(f"\nRows to be dropped: {rows_with_na.sum()} of {len(combined)}")

# For each dropped row, show which column(s) caused it
dropped_report = (
    na_mask[rows_with_na]
    .apply(lambda row: list(row[row].index), axis=1)  # column names where True
)
for idx, cols in dropped_report.items():
    print(f"  row index {idx}: NaN in {cols}")

# Per-column tally - which features are the worst offenders overall
print("\nNaN count per column:")
na_counts = na_mask.sum()
print(na_counts[na_counts > 0].sort_values(ascending=False))

# ==========================================
# 3. Apply the drop (same as before)
# ==========================================
data = combined.dropna()
X_clean = data[X.columns].values
y_clean = data[target].values

print(f"\nX_clean shape (after dropping NaNs): {np.shape(X_clean)}")
