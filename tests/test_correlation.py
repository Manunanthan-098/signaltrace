import numpy as np
import polars as pl

from signaltrace.correlation import compare_correlations


def test_identical_data_has_no_correlation_drift():
    values = np.arange(100, dtype=float)
    dataset = pl.DataFrame(
        {
            "credit_score": values,
            "monthly_income": values * 10 + 100,
            "debt_to_income": values * -0.01 + 1,
        }
    )

    results = compare_correlations(dataset, dataset)

    assert results.height == 3
    assert all(
        value == 0.0
        for value in results["absolute_change"].to_list()
    )
    assert not any(results["drift_detected"].to_list())


def test_changed_correlation_is_detected():
    values = np.arange(500, dtype=float)
    reference = pl.DataFrame(
        {
            "credit_score": values,
            "monthly_income": np.roll(values, 37),
            "debt_to_income": np.roll(values, 91),
        }
    )
    current = pl.DataFrame(
        {
            "credit_score": values,
            "monthly_income": values,
            "debt_to_income": np.roll(values, 91),
        }
    )

    results = compare_correlations(reference, current)

    changed_pair = results.filter(
        pl.col("feature_pair") == "credit_score vs monthly_income"
    )
    assert changed_pair.height == 1
    assert changed_pair["drift_detected"][0]