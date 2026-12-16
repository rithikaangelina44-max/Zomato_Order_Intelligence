
import pandas as pd
from sklearn.model_selection import train_test_split

from src.cleaning import flag_outliers

# Load the cleaned dataset
df = pd.read_csv("data/orders_clean.csv")

print("Cleaned dataset shape:", df.shape)

# Split into training and testing datasets
train, test = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["cancelled"]
)

# Add outlier flags using fences calculated from the training set only.
# This step does not fill or remove any missing values.
train_missing = train.isna().sum()
test_missing = test.isna().sum()
train, test = flag_outliers(train, test)

assert "is_value_outlier" in train.columns
assert "is_value_outlier" in test.columns
assert train[df.columns].isna().sum().equals(train_missing)
assert test[df.columns].isna().sum().equals(test_missing)

# Save both datasets
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)

# Display results
print("\nTraining dataset shape:", train.shape)
print("Testing dataset shape:", test.shape)

print("\nCancellation rate:")
print("Full dataset:", df["cancelled"].mean())
print("Training set:", train["cancelled"].mean())
print("Testing set:", test["cancelled"].mean())

print("\nTrain-test split completed successfully!")
