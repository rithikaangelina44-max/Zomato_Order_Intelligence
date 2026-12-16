
import pandas as pd
from src.cleaning import clean_orders, validate_clean_orders

# Load original raw dataset
raw = pd.read_csv(
    "data/orders.csv",
    keep_default_na=False,
    na_values=[""]
)

print("Raw dataset shape:", raw.shape)

# Clean the dataset
cleaned = clean_orders(raw)

# Validate cleaned dataset
validate_clean_orders(cleaned)

# Save cleaned dataset separately
cleaned.to_csv("data/orders_clean.csv", index=False)

print("\nCleaned dataset saved successfully!")
print("Final shape:", cleaned.shape)
