import numpy as np
import pandas as pd


AUDIT_PATH = "reports/partA_data_audit.md"
MISSING_AUDIT_COLUMNS = [
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
]


def _missing_audit_cells(data):
    """Count missing values in the four columns tracked by Part A."""
    return int(data[MISSING_AUDIT_COLUMNS].isna().sum().sum())


def _append_audit_entries(entries):
    """Add or replace preprocessing rows in the existing cleaning log."""
    with open(AUDIT_PATH, "r", encoding="utf-8") as file:
        audit_text = file.read()

    section_headings = [
        "\n## Exploratory analysis",
        "\n## Data quality report",
        "\n## Hypothesis tests",
    ]
    section_positions = [
        audit_text.find(heading)
        for heading in section_headings
        if audit_text.find(heading) >= 0
    ]
    section_start = min(section_positions) if section_positions else len(audit_text)
    cleaning_log = audit_text[:section_start].rstrip()
    later_sections = audit_text[section_start:]

    replaceable_steps = tuple(
        f"| {step} |" for step, _ in entries
    )
    existing_lines = [
        line for line in cleaning_log.splitlines()
        if not line.startswith(replaceable_steps)
    ]
    new_lines = [
        f"| {step} | {len(data)} | {_missing_audit_cells(data)} |"
        for step, data in entries
    ]

    with open(AUDIT_PATH, "w", encoding="utf-8") as file:
        file.write("\n".join(existing_lines).rstrip())
        file.write("\n")
        file.write("\n".join(new_lines))
        file.write(later_sections)


def clean_orders(df):
    """Clean raw orders in the required four-step order."""
    data = df.copy()
    audit_rows = []

    def record(step, current):
        audit_rows.append({
            "Cleaning step": step,
            "Rows remaining": len(current),
            "Missing cells": _missing_audit_cells(current),
        })

    record("0. Raw input", data)

    # Step 1: Remove exact duplicates, keeping the first occurrence.
    data = data.drop_duplicates().copy()
    record("1. Remove exact duplicates", data)

    # Step 2: Standardise strings and convert text NA into a missing value.
    for column in data.select_dtypes(include="object").columns:
        data[column] = data[column].str.strip()

    data["city"] = data["city"].str.title()
    data["city"] = data["city"].replace("Bangalore", "Bengaluru")
    data["weather"] = data["weather"].replace("NA", np.nan)
    record("2. Standardise strings", data)

    # Step 3: Convert order values and parse each timestamp format explicitly.
    data["order_value_inr"] = (
        data["order_value_inr"]
        .astype(str)
        .str.replace(r"^INR\s*", "", regex=True)
        .str.replace(",", "", regex=False)
    )
    data["order_value_inr"] = pd.to_numeric(
        data["order_value_inr"], errors="raise"
    ).astype(float)

    date_text = data["order_ts"].astype(str)
    year_first = date_text.str.match(r"^\d{4}-\d{2}-\d{2}")
    parsed_dates = pd.Series(
        pd.NaT, index=data.index, dtype="datetime64[ns]"
    )
    parsed_dates.loc[year_first] = pd.to_datetime(
        date_text.loc[year_first],
        format="%Y-%m-%d %H:%M",
        errors="raise",
    )
    parsed_dates.loc[~year_first] = pd.to_datetime(
        date_text.loc[~year_first],
        format="%d/%m/%Y %H:%M",
        errors="raise",
    )
    data["order_ts"] = parsed_dates
    record("3. Correct data types", data)

    # Step 4: Remove zero-item orders and non-positive distances.
    data = data[
        (data["items"] >= 1)
        & (
            data["distance_km"].isna()
            | (data["distance_km"] > 0)
        )
    ].copy()
    record("4. Remove impossible values", data)

    with open(AUDIT_PATH, "w", encoding="utf-8") as file:
        file.write("# Part A – Data Audit\n\n## Cleaning log\n\n")
        file.write("| Cleaning step | Rows remaining | Missing cells |\n")
        file.write("|---|---:|---:|\n")
        for row in audit_rows:
            file.write(
                f"| {row['Cleaning step']} | {row['Rows remaining']} "
                f"| {row['Missing cells']} |\n"
            )

    return data


def validate_clean_orders(df):
    """Fail loudly when a cleaned dataset violates required checks."""
    expected_cities = {
        "Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"
    }

    assert not df.duplicated().any()
    assert set(df["city"].unique()) == expected_cities
    assert (df["items"] >= 1).all()
    assert (df["distance_km"].dropna() > 0).all()
    assert df["order_ts"].notna().all()
    assert df["order_ts"].between(
        pd.Timestamp("2026-01-01 00:00"),
        pd.Timestamp("2026-04-30 23:59"),
    ).all()
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"])

    print("All data-quality assertions passed.")
    print("Cleaned rows:", len(df))


def flag_outliers(train, test):
    """Use training-set IQR fences to flag values in both split sets."""
    q1 = train["order_value_inr"].quantile(0.25)
    q3 = train["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    lower_limit = q1 - 1.5 * iqr
    upper_limit = q3 + 1.5 * iqr

    train = train.copy()
    test = test.copy()
    train["is_value_outlier"] = (
        (train["order_value_inr"] < lower_limit)
        | (train["order_value_inr"] > upper_limit)
    ).astype("int8")
    test["is_value_outlier"] = (
        (test["order_value_inr"] < lower_limit)
        | (test["order_value_inr"] > upper_limit)
    ).astype("int8")

    print("IQR Outlier Detection (fences learned from training only)")
    print("Lower limit:", lower_limit)
    print("Upper limit:", upper_limit)
    print("Training outliers:", int(train["is_value_outlier"].sum()))
    print("Testing outliers:", int(test["is_value_outlier"].sum()))

    _append_audit_entries([
        ("5. Add outlier flags (training)", train),
        ("5. Add outlier flags (testing)", test),
    ])
    return train, test


def impute_train_test(train, test):
    """Impute both splits with medians and mode learned from training only."""
    train = train.copy()
    test = test.copy()

    numeric_columns = train.select_dtypes(include="number").columns
    train_medians = train[numeric_columns].median()
    train[numeric_columns] = train[numeric_columns].fillna(train_medians)
    test[numeric_columns] = test[numeric_columns].fillna(train_medians)

    weather_mode = train["weather"].mode()[0]
    train["weather"] = train["weather"].fillna(weather_mode)
    test["weather"] = test["weather"].fillna(weather_mode)

    assert train.isna().sum().sum() == 0
    assert test.isna().sum().sum() == 0
    assert "is_value_outlier" in train.columns
    assert "is_value_outlier" in test.columns

    print("\nImputation Results (statistics learned from training only)")
    print("Weather mode:", weather_mode)
    print("Training missing values:", int(train.isna().sum().sum()))
    print("Testing missing values:", int(test.isna().sum().sum()))

    _append_audit_entries([
        ("6. Impute values (training)", train),
        ("6. Impute values (testing)", test),
    ])
    return train, test
