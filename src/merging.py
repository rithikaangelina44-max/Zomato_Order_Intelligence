
import pandas as pd


def merge_order_details(train, restaurants, customers):
    """Merge training orders with restaurant and customer details."""

    # Keep the order city as the single city field in the merged data.
    customer_details = customers
    if "city" in customer_details.columns:
        customer_details = customer_details.drop(columns=["city"])

    # Merge restaurant information
    merged = train.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        indicator="_merge_restaurant"
    )

    # Merge customer information
    merged = merged.merge(
        customer_details,
        on="customer_id",
        how="left",
        indicator="_merge_customer",
        suffixes=("", "_customer")
    )

    required_indicators = {"_merge_restaurant", "_merge_customer"}
    assert required_indicators.issubset(merged.columns)
    assert "city_customer" not in merged.columns

    # Check whether all records matched
    print("Restaurant merge results:")
    print(merged["_merge_restaurant"].value_counts())

    print("\nCustomer merge results:")
    print(merged["_merge_customer"].value_counts())

    # Assignment-required validation
    assert (merged["_merge_restaurant"] == "both").all()
    assert (merged["_merge_customer"] == "both").all()

    print("\nAll restaurant and customer records matched!")

    return merged
