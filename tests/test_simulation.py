import polars as pl
import pytest

from signaltrace.correlation import compare_correlations
from signaltrace.synthetic_data import (
    DRIFT_SCENARIOS,
    create_dataset,
    simulate_drift,
)



@pytest.mark.parametrize("scenario", DRIFT_SCENARIOS)
def test_scenario_keeps_dataset_shape_and_columns(scenario):
    reference = create_dataset(200, seed=42, shifted=False)

    simulated = simulate_drift(
        reference,
        scenario,
        severity=0.5,
        seed=7,
    )

    assert simulated.shape == reference.shape
    assert simulated.columns == reference.columns


def test_missing_values_scenario_adds_nulls():
    reference = create_dataset(200, seed=42, shifted=False)

    simulated = simulate_drift(
        reference,
        "missing_values",
        severity=0.5,
        seed=7,
    )

    assert simulated["credit_score"].null_count() > 0


def test_new_category_scenario_adds_a_category():
    reference = create_dataset(200, seed=42, shifted=False)

    simulated = simulate_drift(
        reference,
        "new_category",
        severity=0.5,
        seed=7,
    )

    assert "new_employment_type" in simulated["employment_type"].to_list()


def test_concept_drift_scenario_changes_actual_labels():
    reference = create_dataset(200, seed=42, shifted=False)

    simulated = simulate_drift(
        reference,
        "concept_drift",
        severity=0.5,
        seed=7,
    )

    assert simulated["actual_default"].to_list() != reference["actual_default"].to_list()


def test_unknown_scenario_is_rejected():
    reference = create_dataset(20, seed=42, shifted=False)

    with pytest.raises(ValueError, match="Unknown scenario"):
        simulate_drift(reference, "unknown_scenario")


def test_severity_outside_zero_to_one_is_rejected():
    reference = create_dataset(20, seed=42, shifted=False)

    with pytest.raises(ValueError, match="severity"):
        simulate_drift(reference, "sudden_shift", severity=1.5)


def test_correlation_change_scenario_is_detected():
    reference = create_dataset(500, seed=42, shifted=False)

    simulated = simulate_drift(
        reference,
        "correlation_change",
        severity=1.0,
        seed=7,
    )
    results = compare_correlations(reference, simulated)

    changed_pair = results.filter(
        pl.col("feature_pair") == "credit_score vs monthly_income"
    )
    assert changed_pair.height == 1
    assert changed_pair["drift_detected"][0]