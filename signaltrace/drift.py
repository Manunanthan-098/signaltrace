from math import sqrt

from scipy import stats
import polars as pl


NUMERIC_FEATURES = [
    "credit_score",
    "monthly_income",
    "debt_to_income",
]
CATEGORICAL_FEATURES = ["employment_type"]
SIGNIFICANCE_LEVEL = 0.05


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

        result = stats.ks_2samp(reference_values, current_values)
        rows.append(
            {
                "feature": column,
                "feature_type": "numeric",
                "test": "Kolmogorov-Smirnov",
                "statistic": float(result.statistic),
                "effect_size_measure": "KS distance",
                "effect_size": float(result.statistic),
                "p_value": float(result.pvalue),
            }
        )

    for column in CATEGORICAL_FEATURES:
        reference_values = reference[column].drop_nulls().to_list()
        current_values = current[column].drop_nulls().to_list()

        if not reference_values or not current_values:
            raise ValueError(f"{column} has no usable values to compare.")

        categories = sorted(set(reference_values) | set(current_values))

        if len(categories) < 2:
            statistic = 0.0
            p_value = 1.0
            effect_size = 0.0
        else:
            counts = [
                [reference_values.count(category) for category in categories],
                [current_values.count(category) for category in categories],
            ]
            result = stats.chi2_contingency(counts)
            statistic = float(result.statistic)
            p_value = float(result.pvalue)

            sample_count = sum(sum(row) for row in counts)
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