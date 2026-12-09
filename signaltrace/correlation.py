from itertools import combinations

import numpy as np
import polars as pl
from scipy import stats


NUMERIC_FEATURES = [
    "credit_score",
    "monthly_income",
    "debt_to_income",
]
SIGNIFICANCE_LEVEL = 0.05


def compare_correlations(
    reference: pl.DataFrame,
    current: pl.DataFrame,
) -> pl.DataFrame:
    rows = []

    for first_feature, second_feature in combinations(NUMERIC_FEATURES, 2):
        reference_pair = (
            reference
            .select(first_feature, second_feature)
            .drop_nulls()
        )
        current_pair = (
            current
            .select(first_feature, second_feature)
            .drop_nulls()
        )

        if reference_pair.height < 4 or current_pair.height < 4:
            raise ValueError(
                "Correlation comparison needs at least four complete "
                "rows in both datasets."
            )

        reference_values = reference_pair.to_numpy().astype(float)
        current_values = current_pair.to_numpy().astype(float)

        reference_first = reference_values[:, 0]
        reference_second = reference_values[:, 1]
        current_first = current_values[:, 0]
        current_second = current_values[:, 1]

        if (
            np.std(reference_first) == 0
            or np.std(reference_second) == 0
            or np.std(current_first) == 0
            or np.std(current_second) == 0
        ):
            continue

        reference_correlation = float(
            np.corrcoef(reference_first, reference_second)[0, 1]
        )
        current_correlation = float(
            np.corrcoef(current_first, current_second)[0, 1]
        )

        # Fisher's transform gives a test for the difference between two
        # independent Pearson correlations.
        reference_r = np.clip(reference_correlation, -0.999999, 0.999999)
        current_r = np.clip(current_correlation, -0.999999, 0.999999)

        standard_error = np.sqrt(
            1 / (reference_pair.height - 3)
            + 1 / (current_pair.height - 3)
        )
        z_score = (
            np.arctanh(reference_r) - np.arctanh(current_r)
        ) / standard_error
        p_value = float(2 * stats.norm.sf(abs(z_score)))

        rows.append(
            {
                "feature_pair": f"{first_feature} vs {second_feature}",
                "reference_correlation": reference_correlation,
                "current_correlation": current_correlation,
                "absolute_change": abs(
                    current_correlation - reference_correlation
                ),
                "p_value": p_value,
            }
        )

    if not rows:
        return pl.DataFrame(
            schema={
                "feature_pair": pl.String,
                "reference_correlation": pl.Float64,
                "current_correlation": pl.Float64,
                "absolute_change": pl.Float64,
                "p_value": pl.Float64,
                "adjusted_p_value": pl.Float64,
                "drift_detected": pl.Boolean,
            }
        )

    adjusted_p_values = stats.false_discovery_control(
        [row["p_value"] for row in rows],
        method="bh",
    )

    for row, adjusted_p_value in zip(rows, adjusted_p_values):
        row["adjusted_p_value"] = float(adjusted_p_value)
        row["drift_detected"] = (
            adjusted_p_value < SIGNIFICANCE_LEVEL
        )

    return pl.DataFrame(rows)