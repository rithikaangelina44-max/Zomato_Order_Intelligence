
import pandas as pd
import numpy as np

from scipy import stats

# Load imputed training data
df = pd.read_csv("data/train_imputed.csv")

ALPHA = 0.05
SAMPLE_SIZE = 500
test_report_rows = []


def markdown_table(dataframe):
    """Render a DataFrame as a Markdown table without extra packages."""
    headers = [str(column) for column in dataframe.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in dataframe.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def replace_audit_section(title, content):
    """Replace a named report section so repeated runs do not duplicate it."""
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


def sample_group(label, mask):
    """Take a reproducible sample after checking the group size."""
    values = df.loc[mask, "delivery_time_min"].dropna()

    if len(values) < SAMPLE_SIZE:
        raise ValueError(
            f"{label} has {len(values)} usable rows; "
            f"{SAMPLE_SIZE} are required for sampling."
        )

    return values.sample(n=SAMPLE_SIZE, random_state=42)


def print_test_results(
    name,
    null_hypothesis,
    alternative_hypothesis,
    statistic,
    p_value,
    significant_interpretation,
    not_significant_interpretation
):
    """Print hypotheses, test output, and its practical interpretation."""
    print(f"\n{name}")
    print("H0:", null_hypothesis)
    print("H1:", alternative_hypothesis)
    print("Test statistic:", statistic)
    print("P-value:", p_value)
    print(f"Significance level: {ALPHA}")

    if p_value < ALPHA:
        print("Decision: Reject H0.")
        print("Business interpretation:", significant_interpretation)
        decision = "Reject H0"
        interpretation = significant_interpretation
    else:
        print("Decision: Fail to reject H0.")
        print("Business interpretation:", not_significant_interpretation)
        decision = "Fail to reject H0"
        interpretation = not_significant_interpretation

    test_report_rows.append({
        "Test": name,
        "H0": null_hypothesis,
        "H1": alternative_hypothesis,
        "Statistic": statistic,
        "P-value": p_value,
        "Alpha": ALPHA,
        "Decision": decision,
        "Business interpretation": interpretation,
    })

# ------------------------------------------------
# 1. Weather: Clear vs Rain
# ------------------------------------------------

clear = sample_group("Clear weather", df["weather"] == "clear")
rain = sample_group("Rainy weather", df["weather"] == "rain")

shapiro_clear = stats.shapiro(clear)
shapiro_rain = stats.shapiro(rain)

print("1. NORMALITY TEST: CLEAR VS RAIN")
for label, result in [
    ("Clear", shapiro_clear),
    ("Rain", shapiro_rain)
]:
    print_test_results(
        f"{label} delivery-time normality (Shapiro-Wilk)",
        "Delivery times follow a normal distribution.",
        "Delivery times do not follow a normal distribution.",
        result.statistic,
        result.pvalue,
        (
            "The sample departs from normality, so use a non-parametric "
            "comparison if either weather group fails this check."
        ),
        (
            "The sample provides no evidence against normality; this check "
            "does not itself show a weather-related delivery difference."
        )
    )

if shapiro_clear.pvalue > ALPHA and shapiro_rain.pvalue > ALPHA:
    test1 = stats.ttest_ind(clear, rain, equal_var=False)
    print("Selected test: Independent Welch's t-test")
else:
    test1 = stats.mannwhitneyu(
        clear, rain, alternative="two-sided"
    )
    print("Selected test: Mann-Whitney U test")

print_test_results(
    "Clear vs rain delivery-time comparison",
    "Delivery times are not different between clear and rainy weather.",
    "Delivery times are different between clear and rainy weather.",
    test1.statistic,
    test1.pvalue,
    (
        "There is evidence that delivery times differ by weather. "
        "This association alone does not prove weather caused the difference."
    ),
    (
        "This sample does not provide enough evidence of a delivery-time "
        "difference between clear and rainy weather."
    )
)

# ------------------------------------------------
# 2. Compare delivery times across cities
# ------------------------------------------------

cities = sorted(df["city"].unique())

city_samples = []
normality_results = []

for city in cities:
    values = sample_group(f"City '{city}'", df["city"] == city)

    city_samples.append(values)

    result = stats.shapiro(values)
    normality_results.append(result)

print("\n2. CITY NORMALITY TESTS")

for city, result in zip(cities, normality_results):
    print_test_results(
        f"{city} delivery-time normality (Shapiro-Wilk)",
        "Delivery times follow a normal distribution.",
        "Delivery times do not follow a normal distribution.",
        result.statistic,
        result.pvalue,
        (
            "This city sample departs from normality; a non-parametric "
            "across-city comparison may be more appropriate."
        ),
        (
            "This city sample provides no evidence against normality; "
            "this is an assumption check, not a city performance result."
        )
    )

if all(result.pvalue > ALPHA for result in normality_results):
    test2 = stats.f_oneway(*city_samples)
    print("Selected test: One-way ANOVA")
else:
    test2 = stats.kruskal(*city_samples)
    print("Selected test: Kruskal-Wallis")

print_test_results(
    "Delivery-time comparison across cities",
    "Delivery times do not differ across cities.",
    "At least one city has a different delivery-time distribution.",
    test2.statistic,
    test2.pvalue,
    (
        "There is evidence that delivery performance differs across cities; "
        "the result does not identify which city differs."
    ),
    (
        "This sample does not provide enough evidence of a delivery-time "
        "difference across cities."
    )
)

# ------------------------------------------------
# 3. Chi-square test: Payment mode vs cancellation
# ------------------------------------------------

observed = pd.crosstab(
    df["payment_mode"],
    df["cancelled"]
)

chi2, p_value, dof, expected = stats.chi2_contingency(
    observed
)

expected_table = pd.DataFrame(
    expected,
    index=observed.index,
    columns=observed.columns
)

print("\n3. CHI-SQUARE TEST")
print("\nObserved frequencies:")
print(observed)

print("\nExpected frequencies:")
print(expected_table.round(2))

print("Degrees of freedom:", dof)
print_test_results(
    "Payment mode vs cancellation (chi-square test)",
    "Payment mode and cancellation are independent.",
    "Payment mode and cancellation are associated.",
    chi2,
    p_value,
    (
        "Cancellation rates are associated with payment mode in this data. "
        "Association does not prove that payment mode causes cancellation."
    ),
    (
        "This sample does not provide enough evidence that cancellation "
        "rates differ by payment mode."
    )
)

# ------------------------------------------------
# 4. 95% Confidence interval for mean delivery time
# ------------------------------------------------

delivery = df["delivery_time_min"]

n = len(delivery)
mean = delivery.mean()
std = delivery.std(ddof=1)

margin = 1.96 * std / np.sqrt(n)

lower = mean - margin
upper = mean + margin

print("\n4. 95% CONFIDENCE INTERVAL")
print("Mean delivery time:", mean)
print("Lower limit:", lower)
print("Upper limit:", upper)

print(
    f"95% Confidence Interval: ({lower:.2f}, {upper:.2f}) minutes"
)
print(
    "Interpretation: If this sampling process were repeated many times, "
    "about 95% of intervals calculated this way would contain the "
    "population mean delivery time."
)

# ------------------------------------------------
# 5. Type I and Type II errors
# ------------------------------------------------

print("\n5. TYPE I AND TYPE II ERRORS")
print(
    "Type I Error: Concluding clear and rainy delivery times differ "
    "when, in reality, they do not."
)
print(
    "Business impact: The platform might spend money or change delivery "
    "promises based on a weather effect that is not real."
)
print(
    "Type II Error: Failing to detect a real difference between clear "
    "and rainy delivery times."
)
print(
    "Business impact: The platform might miss a real need to adjust "
    "delivery estimates or operations during rain."
)

test_report = pd.DataFrame(test_report_rows)
ci_table = pd.DataFrame([{
    "Sample size": n,
    "Mean delivery time (minutes)": mean,
    "Sample standard deviation": std,
    "Lower 95% limit": lower,
    "Upper 95% limit": upper,
}])
statistical_markdown = (
    "All tests use a significance level of 0.05. Shapiro-Wilk normality "
    "checks use reproducible samples of 500 training rows per group.\n\n"
    + markdown_table(test_report)
    + "\n\n### Observed payment and cancellation frequencies\n\n"
    + markdown_table(observed.reset_index())
    + "\n\n### Expected frequencies under independence\n\n"
    + markdown_table(expected_table.reset_index())
    + "\n\n### 95% confidence interval for mean delivery time\n\n"
    + "Formula: mean ± 1.96 × sample standard deviation / sqrt(n).\n\n"
    + markdown_table(ci_table)
    + "\n\n"
    + "The interval procedure is expected to cover the population mean "
    "in about 95% of repeated samples; it is not a 95% probability that "
    "this fixed interval contains the mean.\n\n"
    + "**Type I error:** concluding clear and rainy delivery times differ "
    "when they do not. **Type II error:** failing to detect a real "
    "clear-versus-rain difference."
)
replace_audit_section("Hypothesis tests", statistical_markdown)

print("\nPart A statistical analysis completed!")
