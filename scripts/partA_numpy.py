
import pandas as pd
import numpy as np

# Load imputed training dataset
df = pd.read_csv("data/train_imputed.csv")

# Convert columns into NumPy arrays
cities = np.sort(df["city"].unique())
weather_types = np.sort(df["weather"].unique())

city_values = df["city"].to_numpy()
weather_values = df["weather"].to_numpy()
delivery = df["delivery_time_min"].to_numpy()

# 1. Percentage of deliveries above 60 minutes by city
late = delivery > 60

city_mask = city_values[:, None] == cities[None, :]

late_counts = np.sum(city_mask & late[:, None], axis=0)
total_counts = np.sum(city_mask, axis=0)

numpy_late_percentage = (
    late_counts / total_counts
) * 100

print("NumPy late delivery percentage by city:")
for city, percentage in zip(cities, numpy_late_percentage):
    print(f"{city}: {percentage:.4f}%")

# 2. Calculate 5 x 3 city-weather mean delivery matrix
city_weather_mask = (
    (city_values[:, None, None] == cities[None, :, None])
    & (weather_values[:, None, None] == weather_types[None, None, :])
)

delivery_3d = delivery[:, None, None]

sum_matrix = np.sum(
    np.where(city_weather_mask, delivery_3d, 0),
    axis=0
)

count_matrix = np.sum(city_weather_mask, axis=0)

numpy_mean_matrix = sum_matrix / count_matrix

print("\nNumPy city-weather mean delivery matrix:")
print(pd.DataFrame(
    numpy_mean_matrix,
    index=cities,
    columns=weather_types
))

# 3. Compare NumPy results with Pandas

pandas_late = (
    df.assign(late=df["delivery_time_min"] > 60)
    .groupby("city")["late"]
    .mean()
    .reindex(cities)
    .to_numpy() * 100
)

pandas_matrix = (
    df.pivot_table(
        index="city",
        columns="weather",
        values="delivery_time_min",
        aggfunc="mean"
    )
    .reindex(index=cities, columns=weather_types)
    .to_numpy()
)

late_difference = np.max(
    np.abs(numpy_late_percentage - pandas_late)
)

matrix_difference = np.max(
    np.abs(numpy_mean_matrix - pandas_matrix)
)

print("\nMaximum late percentage difference:", late_difference)
print("Maximum matrix difference:", matrix_difference)

# Verify NumPy and Pandas results
assert np.allclose(numpy_late_percentage, pandas_late, atol=1e-6)
assert np.allclose(numpy_mean_matrix, pandas_matrix, atol=1e-6)

print("\nAll NumPy and Pandas comparisons passed!")
