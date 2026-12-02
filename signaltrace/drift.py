from math import log, sqrt

import numpy as np
import polars as pl
from scipy import stats


NUMERIC_FEATURES = [
    "credit_score",
    "monthly_income",
    "debt_to_income",
]
CATEGORICAL_FEATURES = ["employment_type"]

SIGNIFICANCE_LEVEL = 0.05
PSI_THRESHOLD = 0.20
JENSEN_SHANNON_THRESHOLD = 0.10
SMOOTHING = 1e-6
NUMERIC_BIN_COUNT = 10


def _probabilities(counts: list[int]) -> np.ndarray:
    """Convert counts into smoothed probabilities."""
    values = np.asarray(counts, dtype=float)
    values += SMOOTHING
    return values / values.sum()


def _distribution_distances(
    reference_counts: list[int],
    current_counts: list[int],
) -> tuple[float, float]:
    """Return Population Stability Index and Jensen-Shannon divergence."""
    reference_probabilities = _probabilities(reference_counts)
    current_probabilities = _probabilities(current_counts)

    psi = float(
        np.sum(
            (current_probabilities - reference_probabilities)
            * np.log(current_probabilities / reference_probabilities)
        )
    )

    midpoint = (reference_probabilities + current_probabilities) / 2
    js_divergence = float(
        (
            np.sum(reference_probabilities * np.log2(reference_probabilities / midpoint))
            + np.sum(current_probabilities * np.log2(current_probabilities / midpoint))
        )
        / 2
    )

    return psi, js_divergence


def _numeric_bin_counts(
    reference_values: np.ndarray,
    current_values: np.ndarray,
) -> tuple[list[int], list[int]]:
    """Bin both numeric samples using boundaries based on reference quantiles."""
    quantiles = np.quantile(
        reference_values,
        np.linspace(0, 1, NUMERIC_BIN_COUNT + 1),
    )
    unique_edges = np.unique(quantiles)

    if len(unique_edges) == 1:
        # Give constant reference data a central bin so shifts can still be seen.
        center = float(unique_edges[0])
        width = max(abs(center) * 1e-6, 1e-6)
        edges = np.array(
            [-np.inf, center - width, center + width, np.inf],
            dtype=float,
        )
    else:
        edges = np.concatenate(([-np.inf], unique_edges, [np.inf]))

    reference_counts = np.histogram(reference_values, bins=edges)[0].tolist()
    current_counts = np.histogram(current_values, bins=edges)[0].tolist()

    return reference_counts, current_counts


def compare_distributions(
    reference: pl.DataFrame,
    current: pl.DataFrame,
) -> pl.DataFrame:
    rows = []

    for column in NUMERIC_FEATURES:
        reference_values = reference[column].drop_nulls().to_numpy()
        current_values = current[column].drop_nulls().to_numpy()

        if len(reference_values) == 0 or len(current_values) == 0:
            raise ValueError(f"{column} has no usable values to compare.")

        ks_result = stats.ks_2samp(reference_values, current_values)

        reference_counts, current_counts = _numeric_bin_counts(
            reference_values,
            current_values,
        )
        psi, js_divergence = _distribution_distances(
            reference_counts,
            current_counts,
        )

        rows.append(
            {
                "feature": column,
                "feature_type": "numeric",
                "test": "Kolmogorov-Smirnov",
                "statistic": float(ks_result.statistic),
                "effect_size_measure": "KS distance",
                "effect_size": float(ks_result.statistic),
                "p_value": float(ks_result.pvalue),
                "psi": psi,
                "psi_drift_detected": psi >= PSI_THRESHOLD,
                "jensen_shannon_divergence": js_divergence,
                "js_drift_detected": js_divergence >= JENSEN_SHANNON_THRESHOLD,
            }
        )

    for column in CATEGORICAL_FEATURES:
        reference_values = reference[column].drop_nulls().to_list()
        current_values = current[column].drop_nulls().to_list()

        if not reference_values or not current_values:
            raise ValueError(f"{column} has no usable values to compare.")

        categories = sorted(set(reference_values) | set(current_values))

        reference_counts = [
            reference_values.count(category)
            for category in categories
        ]
        current_counts = [
            current_values.count(category)
            for category in categories
        ]

        psi, js_divergence = _distribution_distances(
            reference_counts,
            current_counts,
        )

        if len(categories) < 2:
            statistic = 0.0
            p_value = 1.0
            effect_size = 0.0
        else:
            contingency_table = [reference_counts, current_counts]
            chi_square_result = stats.chi2_contingency(contingency_table)

            statistic = float(chi_square_result.statistic)
            p_value = float(chi_square_result.pvalue)

            sample_count = sum(reference_counts) + sum(current_counts)
            dimension_factor = min(2 - 1, len(categories) - 1)
            effect_size = sqrt(
                statistic / (sample_count * dimension_factor)
            )

        rows.append(
            {
                "feature": column,
                "feature_type": "categorical",
                "test": "Chi-square",
                "statistic": statistic,
                "effect_size_measure": "Cramér's V",
                "effect_size": effect_size,
                "p_value": p_value,
                "psi": psi,
                "psi_drift_detected": psi >= PSI_THRESHOLD,
                "jensen_shannon_divergence": js_divergence,
                "js_drift_detected": js_divergence >= JENSEN_SHANNON_THRESHOLD,
            }
        )

    adjusted_p_values = stats.false_discovery_control(
        [row["p_value"] for row in rows],
        method="bh",
    )

    for row, adjusted_p_value in zip(rows, adjusted_p_values):
        row["adjusted_p_value"] = float(adjusted_p_value)
        row["drift_detected"] = adjusted_p_value < SIGNIFICANCE_LEVEL

    return pl.DataFrame(rows)