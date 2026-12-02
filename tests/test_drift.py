import polars as pl

from signaltrace.drift import compare_distributions


def make_dataset() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "credit_score": [600, 620, 640, 660, 680],
            "monthly_income": [30000, 35000, 40000, 45000, 50000],
            "debt_to_income": [0.20, 0.25, 0.30, 0.35, 0.40],
            "employment_type": ["salaried", "self-employed", "salaried", "contract", "salaried"],
        }
    )


def test_drift_results_include_all_features_and_effect_sizes():
    dataset = make_dataset()

    results = compare_distributions(dataset, dataset)

    assert results.height == 4
    assert set(results["feature"].to_list()) == {
        "credit_score",
        "monthly_income",
        "debt_to_income",
        "employment_type",
    }
    assert "effect_size_measure" in results.columns
    assert "effect_size" in results.columns


def test_identical_datasets_have_zero_effect_and_no_drift():
    dataset = make_dataset()

    results = compare_distributions(dataset, dataset)

    assert results["effect_size"].to_list() == [0.0, 0.0, 0.0, 0.0]
    assert results["drift_detected"].to_list() == [False, False, False, False]


def test_psi_and_jensen_shannon_are_zero_for_identical_data():
    dataset = make_dataset()

    results = compare_distributions(dataset, dataset)

    assert "psi" in results.columns
    assert "psi_drift_detected" in results.columns
    assert "jensen_shannon_divergence" in results.columns
    assert "js_drift_detected" in results.columns

    assert all(value == 0.0 for value in results["psi"].to_list())
    assert all(
        value == 0.0
        for value in results["jensen_shannon_divergence"].to_list()
    )
    assert not any(results["psi_drift_detected"].to_list())
    assert not any(results["js_drift_detected"].to_list())


def test_large_distribution_shift_triggers_psi_and_js_alerts():
    reference = make_dataset()
    shifted = pl.DataFrame(
        {
            "credit_score": [780, 790, 800, 810, 820],
            "monthly_income": [90000, 95000, 100000, 105000, 110000],
            "debt_to_income": [0.70, 0.75, 0.80, 0.85, 0.90],
            "employment_type": ["other", "other", "other", "other", "other"],
        }
    )

    results = compare_distributions(reference, shifted)

    assert results["psi_drift_detected"].any()
    assert results["js_drift_detected"].any()