
import pandas as pd

# Load the merged training dataset
df = pd.read_csv("data/train_merged.csv")

print("Merged dataset shape:", df.shape)

# 1. Aggregate statistics by city and weather
city_weather_summary = (
    df.groupby(["city", "weather"])
    .agg(
        mean_delivery_time=("delivery_time_min", "mean"),
        order_count=("delivery_time_min", "count"),
        cancellation_rate=("cancelled", "mean")
    )
    .reset_index()
)

# Convert cancellation rate into percentage
city_weather_summary["cancellation_rate"] *= 100

print("\nCity and Weather Summary:")
print(city_weather_summary.to_string(index=False))

# 2. Calculate percentage of deliveries above 60 minutes by city
df["late_delivery"] = df["delivery_time_min"] > 60

city_late_summary = (
    df.groupby("city")
    .agg(
        total_orders=("late_delivery", "count"),
        late_orders=("late_delivery", "sum"),
        late_delivery_percentage=("late_delivery", "mean")
    )
    .reset_index()
)

city_late_summary["late_delivery_percentage"] *= 100

print("\nLate Delivery Percentage by City:")
print(city_late_summary.to_string(index=False))

# Save the summaries
city_weather_summary.to_csv(
    "reports/city_weather_summary.csv",
    index=False
)

city_late_summary.to_csv(
    "reports/city_late_delivery_summary.csv",
    index=False
)

print("\nCity and weather analysis completed successfully!")
