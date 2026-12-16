
import pandas as pd

from src.merging import merge_order_details

# Load datasets
train = pd.read_csv("data/train_imputed.csv")
restaurants = pd.read_csv("data/restaurants.csv")
customers = pd.read_csv("data/customers.csv")

print("Training dataset:", train.shape)
print("Restaurants dataset:", restaurants.shape)
print("Customers dataset:", customers.shape)

# Merge datasets
merged = merge_order_details(
    train,
    restaurants,
    customers
)

# Save merged dataset
merged.to_csv("data/train_merged.csv", index=False)

print("\nMerged dataset shape:", merged.shape)
print("Merged dataset saved successfully!")
