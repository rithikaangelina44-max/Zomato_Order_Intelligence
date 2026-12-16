
import pandas as pd
import numpy as np


def markdown_table(dataframe):
    """Convert a small results table to Markdown without extra dependencies."""
    headers = [str(column) for column in dataframe.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in dataframe.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def replace_audit_section(title, content):
    """Replace a named report section so repeated runs stay reproducible."""
    audit_path = "reports/partA_data_audit.md"
    heading = f"\n## {title}"
    with open(audit_path, "r", encoding="utf-8") as file:
        audit_text = file.read()

    section_start = audit_text.find(heading)
    if section_start >= 0:
        next_section = audit_text.find("\n## ", section_start + len(heading))
        if next_section < 0:
            audit_text = audit_text[:section_start].rstrip()
        else:
            audit_text = (
                audit_text[:section_start].rstrip()
                + audit_text[next_section:]
            )

    with open(audit_path, "w", encoding="utf-8") as file:
        file.write(audit_text.rstrip())
        file.write(f"\n\n## {title}\n\n{content.strip()}\n")


# Load imputed training data
df = pd.read_csv("data/train_imputed.csv")

# 1. Skewness before and after log transformation
columns = ["delivery_time_min", "order_value_inr"]

skew_results = []

for col in columns:
    original_skew = df[col].skew()
    log_skew = np.log1p(df[col]).skew()

    skew_results.append({
        "Feature": col,
        "Skewness Before Log": original_skew,
        "Skewness After Log": log_skew
    })

skew_table = pd.DataFrame(skew_results)

print("SKEWNESS ANALYSIS")
print(skew_table.to_string(index=False))

# 2. Three features most correlated with delivery time
numeric_df = df.select_dtypes(include="number")

correlations = (
    numeric_df.corr()["delivery_time_min"]
    .drop("delivery_time_min")
)

top_three = correlations.reindex(
    correlations.abs().sort_values(ascending=False).index
).head(3)

print("\nTOP THREE FEATURES CORRELATED WITH DELIVERY TIME")
print(top_three)

# 3. Data quality report
raw = pd.read_csv(
    "data/orders.csv",
    keep_default_na=False,
    na_values=[""]
)

cleaned = pd.read_csv("data/orders_clean.csv")

missing_cells = int(
    cleaned[
        ["distance_km", "prep_time_min", "rider_load", "weather"]
    ].isna().sum().sum()
)

raw_deduplicated = raw.drop_duplicates()
duplicate_rows = len(raw) - len(raw_deduplicated)

# Count weather text NA values after exact duplicates are removed
weather_na = int(
    (raw_deduplicated["weather"].astype(str).str.strip() == "NA").sum()
)

items = pd.to_numeric(raw_deduplicated["items"], errors="coerce")
distance = pd.to_numeric(
    raw_deduplicated["distance_km"], errors="coerce"
)
valid_values = (
    (items >= 1)
    & (distance.isna() | (distance > 0))
)
impossible_rows = int((~valid_values).sum())
zero_item_rows = int((items == 0).sum())
negative_distance_rows = int((distance < 0).sum())

missing_fields = ["distance_km", "prep_time_min", "rider_load"]
missing_rows_mask = raw_deduplicated[missing_fields].isna().any(axis=1)
missing_rows_mask |= (
    raw_deduplicated["weather"].astype(str).str.strip() == "NA"
)
completeness_rows = int(missing_rows_mask.sum())

date_text = raw_deduplicated["order_ts"].astype(str)
year_first = date_text.str.match(r"^\d{4}-\d{2}-\d{2}")
raw_city = raw_deduplicated["city"].astype(str)
standard_city = raw_city.str.strip().str.title().replace(
    "Bangalore", "Bengaluru"
)
city_inconsistent = raw_city != standard_city
order_value_text = (
    raw_deduplicated["order_value_inr"]
    .astype(str)
    .str.match(r"^INR\s*\d", case=False)
)
date_format_inconsistent = ~year_first
formatting_rows = int(pd.DataFrame({
    "date_format": date_format_inconsistent,
    "city": city_inconsistent,
    "order_value": order_value_text,
}).any(axis=1).sum())
consistency_rows = duplicate_rows + formatting_rows

# Parse timestamps using the same two formats as the cleaning step.
parsed_dates = pd.Series(
    pd.NaT, index=raw_deduplicated.index, dtype="datetime64[ns]"
)
parsed_dates.loc[year_first] = pd.to_datetime(
    date_text.loc[year_first],
    format="%Y-%m-%d %H:%M",
    errors="coerce"
)
parsed_dates.loc[~year_first] = pd.to_datetime(
    date_text.loc[~year_first],
    format="%d/%m/%Y %H:%M",
    errors="coerce"
)
invalid_timestamps = int(
    (~parsed_dates.between(
        pd.Timestamp("2026-01-01 00:00"),
        pd.Timestamp("2026-04-30 23:59")
    )).sum()
)

quality_report = pd.DataFrame([
    {
        "Dimension": "Accuracy",
        "Defect": (
            f"{zero_item_rows} zero-item rows and "
            f"{negative_distance_rows} negative-distance rows"
        ),
        "Count": impossible_rows,
        "Cleaning action": (
            "Step 4 removed zero-item rows and negative distances"
        )
    },
    {
        "Dimension": "Completeness",
        "Defect": (
            f"Missing input values or text NA in {completeness_rows} rows "
            f"({weather_na} text-NA weather rows; {missing_cells} missing "
            "cells remain after cleaning)"
        ),
        "Count": completeness_rows,
        "Cleaning action": (
            "Step 2 converts text NA; imputation uses training-only values"
        )
    },
    {
        "Dimension": "Consistency",
        "Defect": (
            f"{duplicate_rows} duplicate rows and {formatting_rows} rows "
            "with date, city or order-value formatting inconsistencies"
        ),
        "Count": consistency_rows,
        "Cleaning action": (
            "Steps 1-3 deduplicate, standardise strings, parse dates and "
            "convert order values"
        )
    },
    {
        "Dimension": "Timeliness",
        "Defect": (
            "Timestamps outside 2026-01-01 through 2026-04-30 "
            "or in the future"
        ),
        "Count": invalid_timestamps,
        "Cleaning action": (
            "Step 3 parsed and checked the required timestamp window"
        )
    }
])

print("\nDATA QUALITY REPORT")
print(quality_report.to_string(index=False))

# Save reports
skew_table.to_csv("reports/partA_skewness.csv", index=False)
top_three.rename("correlation").to_csv(
    "reports/partA_top_correlations.csv"
)
quality_report.to_csv(
    "reports/partA_data_quality.csv", index=False
)

exploration_markdown = (
    "### Skewness before and after log1p\n\n"
    + markdown_table(skew_table)
    + "\n\n### Three features most correlated with delivery time\n\n"
    + markdown_table(
        top_three.rename_axis("Feature")
        .rename("Correlation")
        .reset_index()
    )
)
replace_audit_section("Exploratory analysis", exploration_markdown)
replace_audit_section("Data quality report", markdown_table(quality_report))

print("\nEDA and data quality analysis completed!")
