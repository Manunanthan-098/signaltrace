import polars as pl


BASE_REQUIRED_COLUMNS = {
    "credit_score",
    "monthly_income",
    "debt_to_income",
    "employment_type",
    "actual_default",
}

PREDICTION_COLUMNS = {
    "predicted_default_probability",
    "predicted_default",
}

# Full schema used by the existing prediction-based workflow and upload help.
REQUIRED_COLUMNS = BASE_REQUIRED_COLUMNS | PREDICTION_COLUMNS

BASE_NUMERIC_COLUMNS = [
    "credit_score",
    "monthly_income",
    "debt_to_income",
    "actual_default",
]
PREDICTION_NUMERIC_COLUMNS = [
    "predicted_default_probability",
    "predicted_default",
]
BINARY_COLUMNS = [
    "predicted_default",
    "actual_default",
]


def validate_dataset(
    data: pl.DataFrame,
    name: str,
    *,
    require_predictions: bool = True,
) -> tuple[pl.DataFrame, list[str]]:
    errors = []

    if data.is_empty():
        return data, [f"{name} dataset has no rows."]

    required_columns = set(BASE_REQUIRED_COLUMNS)
    if require_predictions:
        required_columns |= PREDICTION_COLUMNS

    missing_columns = sorted(required_columns.difference(data.columns))
    if missing_columns:
        return data, [
            f"{name} dataset is missing columns: "
            + ", ".join(missing_columns)
        ]

    numeric_columns = [
        column
        for column in BASE_NUMERIC_COLUMNS + PREDICTION_NUMERIC_COLUMNS
        if column in data.columns
    ]

    normalized = data

    for column in numeric_columns:
        original_values = normalized[column]
        converted_values = original_values.cast(
            pl.Float64,
            strict=False,
        )

        invalid_number_count = (
            converted_values.null_count() - original_values.null_count()
        )

        if invalid_number_count > 0:
            errors.append(
                f"{name} column '{column}' contains "
                f"{invalid_number_count} non-numeric value(s)."
            )
        else:
            normalized = normalized.with_columns(converted_values)

    if errors:
        return normalized, errors

    for column in numeric_columns:
        values = normalized[column]

        if values.null_count() > 0:
            errors.append(
                f"{name} column '{column}' contains missing values."
            )

        non_null_values = values.drop_nulls()
        if (
            len(non_null_values) > 0
            and not non_null_values.is_finite().all()
        ):
            errors.append(
                f"{name} column '{column}' contains NaN or infinite values."
            )

    if errors:
        return normalized, errors

    allowed_ranges = {
        "credit_score": (300.0, 850.0),
        "debt_to_income": (0.0, 1.0),
        "predicted_default_probability": (0.0, 1.0),
    }

    for column, (minimum, maximum) in allowed_ranges.items():
        if column not in normalized.columns:
            continue

        values = normalized[column]
        if values.min() < minimum or values.max() > maximum:
            errors.append(
                f"{name} column '{column}' must be between "
                f"{minimum:g} and {maximum:g}."
            )

    if (normalized["monthly_income"] < 0).any():
        errors.append(
            f"{name} column 'monthly_income' cannot contain negative values."
        )

    for column in BINARY_COLUMNS:
        if column not in normalized.columns:
            continue

        labels = set(normalized[column].unique().to_list())
        invalid_labels = labels.difference({0.0, 1.0})

        if invalid_labels:
            errors.append(
                f"{name} column '{column}' must contain only 0 or 1."
            )

    actual_classes = set(
        normalized["actual_default"].unique().to_list()
    )
    if actual_classes != {0.0, 1.0}:
        errors.append(
            f"{name} column 'actual_default' must contain both 0 and 1 "
            "so ROC AUC can be calculated."
        )

    employment_types = normalized["employment_type"].cast(pl.String)
    if employment_types.null_count() > 0:
        errors.append(
            f"{name} column 'employment_type' contains missing values."
        )
    elif any(
        not value.strip()
        for value in employment_types.to_list()
    ):
        errors.append(
            f"{name} column 'employment_type' contains blank values."
        )

    return normalized, errors