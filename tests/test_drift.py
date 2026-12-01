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