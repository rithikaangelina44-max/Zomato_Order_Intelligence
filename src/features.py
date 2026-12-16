import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "rider_load",
    "promo_used",
    "rating",
    "avg_prep_min",
    "price_tier",
    "restaurant_order_count",
    "hour",
    "peak_hour",
    "hour_sin",
    "hour_cos",
    "distance_rain_km",
]

CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_band",
]

LEAKAGE_REGISTER = [
    ("order_id", "Unique order identifier; not an order-time signal."),
    ("customer_id", "Identifier; customer history is not part of this model."),
    ("restaurant_id", "Raw identifier; represented by training frequency and restaurant attributes."),
    ("order_ts", "Raw timestamp is transformed into hour and cyclical features."),
    ("delivery_time_min", "Outcome/ETA target; unavailable before delivery."),
    ("cancelled", "Outcome target; not known when the prediction is made."),
    ("refund_issued", "Recorded after the order outcome; direct target leakage."),
    ("prep_time_min", "Observed preparation duration; unavailable at order time."),
    ("is_value_outlier", "Offline quality flag; not a serving-time input."),
]


def build_features(df, freq_counts):
    """Create stable order-time features from raw order rows."""
    data = df.copy()
    restaurants = pd.read_csv("data/restaurants.csv")
    data = data.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        validate="many_to_one",
    )

    order_time = pd.to_datetime(data["order_ts"], errors="raise")
    data["hour"] = order_time.dt.hour.astype(float)
    data["peak_hour"] = (
        order_time.dt.hour.between(19, 21).astype("int8")
    )
    data["hour_sin"] = np.sin(2 * np.pi * data["hour"] / 24)
    data["hour_cos"] = np.cos(2 * np.pi * data["hour"] / 24)

    data["restaurant_order_count"] = (
        data["restaurant_id"].map(freq_counts).fillna(0).astype(float)
    )
    rainy_order = data["weather"].map({
        "clear": 0.0,
        "rain": 1.0,
        "heavy_rain": 1.0,
    })
    data["distance_rain_km"] = data["distance_km"] * rainy_order
    data["distance_band"] = pd.cut(
        data["distance_km"],
        bins=[-np.inf, 2, 5, np.inf],
        labels=["short", "medium", "long"],
        right=False,
    )

    excluded = [
        "order_id",
        "customer_id",
        "restaurant_id",
        "order_ts",
        "delivery_time_min",
        "cancelled",
        "refund_issued",
        "prep_time_min",
        "is_value_outlier",
    ]
    return data.drop(columns=excluded, errors="ignore")


def make_preprocessor(drop_first):
    """Build training-fitted imputation, scaling and categorical encoding."""
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "one_hot",
            OneHotEncoder(
                drop="first" if drop_first else None,
                handle_unknown="ignore",
            ),
        ),
    ])

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def make_model_pipeline(estimator, freq_counts, drop_first):
    """Create the shared, serializable feature-to-model pipeline."""
    return Pipeline([
        (
            "build_features",
            FunctionTransformer(
                build_features,
                kw_args={"freq_counts": freq_counts},
                validate=False,
            ),
        ),
        ("preprocess", make_preprocessor(drop_first=drop_first)),
        ("model", estimator),
    ])


def training_frequency_counts(train):
    """Return restaurant frequencies calculated from training orders only."""
    return train["restaurant_id"].value_counts().to_dict()
