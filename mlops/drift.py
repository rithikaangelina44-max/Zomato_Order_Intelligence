"""Compute reference-versus-current KS and PSI drift diagnostics."""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


NUMERIC_INPUTS = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]
WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]


def _smoothed_shares(counts):
    shares = np.asarray(counts, dtype=float)
    if np.any(shares == 0):
        shares = shares + np.where(shares == 0, 1e-4, 0)
    total = shares.sum()
    if total == 0:
        raise ValueError("Cannot calculate a distribution from zero rows.")
    return shares / total


def _psi(expected_counts, actual_counts):
    expected = _smoothed_shares(expected_counts)
    actual = _smoothed_shares(actual_counts)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def numeric_drift(reference, current, feature):
    expected = pd.to_numeric(reference[feature], errors="coerce").dropna().to_numpy()
    actual = pd.to_numeric(current[feature], errors="coerce").dropna().to_numpy()
    if not len(expected) or not len(actual):
        raise ValueError(f"{feature} must have non-missing values in both sets.")
    quantiles = np.quantile(expected, np.linspace(0, 1, 11))
    edges = np.unique(quantiles)
    if len(edges) <= 2:
        edges = np.array([-np.inf, np.inf])
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf
    expected_counts, _ = np.histogram(expected, bins=edges)
    actual_counts, _ = np.histogram(actual, bins=edges)
    ks = ks_2samp(expected, actual)
    return {
        "feature": feature,
        "model_feature": feature != "prep_time_min",
        "bins": len(edges) - 1,
        "ks_statistic": float(ks.statistic),
        "ks_p_value": float(ks.pvalue),
        "psi": _psi(expected_counts, actual_counts),
    }


def weather_drift(reference, current):
    def counts(series):
        normalized = series.fillna("missing").astype(str)
        return [
            int((normalized == category).sum())
            for category in WEATHER_CATEGORIES
        ]

    return {
        "feature": "weather",
        "model_feature": True,
        "bins": len(WEATHER_CATEGORIES),
        "ks_statistic": None,
        "ks_p_value": None,
        "psi": _psi(counts(reference["weather"]), counts(current["weather"])),
    }


def drift_table(reference, current):
    rows = [
        numeric_drift(reference, current, feature)
        for feature in NUMERIC_INPUTS
    ]
    rows.append(weather_drift(reference, current))
    for row in rows:
        row["status"] = (
            "no drift" if row["psi"] < 0.1
            else "monitor" if row["psi"] <= 0.2
            else "significant drift"
        )
    return rows


def make_shifted_test(test):
    shifted = test.copy()
    shifted["distance_km"] = shifted["distance_km"] + 4
    target_heavy_count = int(round(0.25 * len(shifted)))
    current_heavy_count = int(
        shifted["weather"].eq("heavy_rain").sum()
    )
    relabel_count = target_heavy_count - current_heavy_count
    candidates = shifted.index[~shifted["weather"].eq("heavy_rain")]
    if relabel_count < 0 or relabel_count > len(candidates):
        raise ValueError("Could not construct the specified weather shift.")
    chosen = np.random.default_rng(42).choice(
        candidates.to_numpy(), size=relabel_count, replace=False
    )
    shifted.loc[chosen, "weather"] = "heavy_rain"
    assert int(shifted["weather"].eq("heavy_rain").sum()) == target_heavy_count
    return shifted


def format_table(rows):
    headings = [
        "Input",
        "Model feature?",
        "Bins used",
        "KS statistic",
        "KS p-value",
        "PSI",
        "Drift status",
    ]
    output = [
        "| " + " | ".join(headings) + " |",
        "| " + " | ".join("---" for _ in headings) + " |",
    ]
    for row in rows:
        output.append(
            "| "
            + " | ".join([
                row["feature"],
                "yes" if row["model_feature"] else "no",
                str(row["bins"]),
                "N/A" if row["ks_statistic"] is None else f'{row["ks_statistic"]:.6f}',
                "N/A" if row["ks_p_value"] is None else f'{row["ks_p_value"]:.6g}',
                f'{row["psi"]:.6f}',
                row["status"],
            ])
            + " |"
        )
    return "\n".join(output)
