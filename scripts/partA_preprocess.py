
import pandas as pd

from src.cleaning import impute_train_test

# Load the training and testing datasets
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

print("Original training shape:", train.shape)
print("Original testing shape:", test.shape)

# Outlier flags and their training-only fences are created during splitting.
if "is_value_outlier" not in train.columns or "is_value_outlier" not in test.columns:
    raise ValueError(
        "Outlier flags are missing. Run scripts/partA_split.py first."
    )

# Impute with training-only statistics; do not recalculate outlier flags.
train, test = impute_train_test(train, test)

# Confirm the final datasets retain the outlier flag and have no missing data.
assert "is_value_outlier" in train.columns
assert "is_value_outlier" in test.columns
assert train.isna().sum().sum() == 0
assert test.isna().sum().sum() == 0

# Save the final datasets
train.to_csv("data/train_imputed.csv", index=False)
test.to_csv("data/test_imputed.csv", index=False)

print("\nFinal training shape:", train.shape)
print("Final testing shape:", test.shape)

print("\nPreprocessing completed successfully!")
