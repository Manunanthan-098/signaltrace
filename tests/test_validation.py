import polars as pl

from signaltrace.validation import validate_dataset


def make_dataset() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "actual_default": [0, 1, 0, 1],
            "credit_score": [600, 650, 700, 750],
            "debt_to_income": [0.20, 0.40, 0.30, 0.50],
            "employment_type": [
                "salaried",
                "self-employed",
                "contract",
                "salaried",
            ],
            "monthly_income": [30000, 45000, 50000, 60000],
            "predicted_default": [0, 1, 0, 1],
            "predicted_default_probability": [0.10, 0.90, 0.30, 0.70],
        }
    )


def test_valid_dataset_has_no_validation_errors():
    dataset = make_dataset()

    validated_dataset, errors = validate_dataset(dataset, "Test")

    assert errors == []
    assert validated_dataset.height == 4


def test_missing_required_column_is_reported():
    dataset = make_dataset().drop("monthly_income")

    _, errors = validate_dataset(dataset, "Test")

    assert errors


def test_probability_outside_zero_to_one_is_reported():
    dataset = make_dataset().with_columns(
        pl.Series(
            "predicted_default_probability",
            [0.10, 1.20, 0.30, 0.70],
        )
    )

    _, errors = validate_dataset(dataset, "Test")

    assert errors

def test_dataset_without_prediction_columns_passes_when_predictions_are_optional():
    dataset = make_dataset().drop(
        "predicted_default",
        "predicted_default_probability",
    )

    validated_dataset, errors = validate_dataset(
        dataset,
        "Test",
        require_predictions=False,
    )

    assert errors == []
    assert validated_dataset.height == 4
    assert "predicted_default" not in validated_dataset.columns
    assert "predicted_default_probability" not in validated_dataset.columns