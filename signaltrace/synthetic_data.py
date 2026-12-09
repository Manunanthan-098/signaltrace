from pathlib import Path

import numpy as np
import polars as pl


PROJECT_DIR = Path(__file__).resolve().parents[1]
SAMPLE_DIR = PROJECT_DIR / "data" / "sample"

DRIFT_SCENARIOS = [
    "sudden_shift",
    "gradual_shift",
    "missing_values",
    "new_category",
    "correlation_change",
    "concept_drift",
]


def create_dataset(rows: int, seed: int, *, shifted: bool) -> pl.DataFrame:
    rng = np.random.default_rng(seed)

    if shifted:
        credit_mean, credit_std = 660, 55
        income_median, income_spread = 5200, 0.55
        debt_alpha, debt_beta = 3, 6
        employment_probs = [0.50, 0.30, 0.20]
        prediction_noise = 0.30
    else:
        credit_mean, credit_std = 700, 42
        income_median, income_spread = 6200, 0.45
        debt_alpha, debt_beta = 2, 8
        employment_probs = [0.65, 0.20, 0.15]
        prediction_noise = 0.12

    credit_score = np.clip(
        rng.normal(credit_mean, credit_std, rows), 300, 850
    )
    monthly_income = np.clip(
        rng.lognormal(np.log(income_median), income_spread, rows),
        800,
        25000,
    )
    debt_to_income = rng.beta(debt_alpha, debt_beta, rows)
    employment_type = rng.choice(
        ["salaried", "contractor", "self_employed"],
        size=rows,
        p=employment_probs,
    )

    risk_logit = (
        -0.8
        + (700 - credit_score) / 85
        + (debt_to_income - 0.25) * 3
        + (5000 - monthly_income) / 5000 * 0.4
    )
    default_probability = 1 / (1 + np.exp(-risk_logit))
    actual_default = rng.binomial(1, default_probability)

    predicted_probability = np.clip(
        default_probability + rng.normal(0, prediction_noise, rows),
        0.01,
        0.99,
    )
    predicted_default = (predicted_probability >= 0.35).astype(np.int8)

    return pl.DataFrame(
        {
            "credit_score": credit_score,
            "monthly_income": monthly_income,
            "debt_to_income": debt_to_income,
            "employment_type": employment_type,
            "predicted_default_probability": predicted_probability,
            "predicted_default": predicted_default,
            "actual_default": actual_default,
        }
    )


def simulate_drift(
    reference: pl.DataFrame,
    scenario: str,
    *,
    severity: float = 0.5,
    seed: int = 123,
) -> pl.DataFrame:
    """Return a copy of reference data modified for one drift scenario.

    Severity must be between 0.0 and 1.0. The function never changes the
    reference DataFrame itself.
    """
    if scenario not in DRIFT_SCENARIOS:
        choices = ", ".join(DRIFT_SCENARIOS)
        raise ValueError(f"Unknown scenario {scenario!r}. Choose from: {choices}")

    if not 0.0 <= severity <= 1.0:
        raise ValueError("severity must be between 0.0 and 1.0.")

    if reference.height == 0:
        raise ValueError("Cannot simulate drift on an empty dataset.")

    rng = np.random.default_rng(seed)
    simulated = reference.clone()
    row_count = simulated.height
    change_count = max(1, int(row_count * 0.4 * severity)) if severity > 0 else 0

    if scenario == "sudden_shift":
        simulated = simulated.with_columns(
            pl.Series(
                "credit_score",
                np.clip(
                    simulated["credit_score"].to_numpy() - 80 * severity,
                    300,
                    850,
                ),
            ),
            pl.Series(
                "monthly_income",
                np.clip(
                    simulated["monthly_income"].to_numpy()
                    * (1 - 0.6 * severity),
                    800,
                    25000,
                ),
            ),
            pl.Series(
                "debt_to_income",
                np.clip(
                    simulated["debt_to_income"].to_numpy()
                    + 0.5 * severity,
                    0,
                    1,
                ),
            ),
        )

    elif scenario == "gradual_shift":
        progress = np.linspace(0, 1, row_count)
        shift = severity * progress

        simulated = simulated.with_columns(
            pl.Series(
                "credit_score",
                np.clip(
                    simulated["credit_score"].to_numpy() - 80 * shift,
                    300,
                    850,
                ),
            ),
            pl.Series(
                "monthly_income",
                np.clip(
                    simulated["monthly_income"].to_numpy()
                    * (1 - 0.6 * shift),
                    800,
                    25000,
                ),
            ),
            pl.Series(
                "debt_to_income",
                np.clip(
                    simulated["debt_to_income"].to_numpy()
                    + 0.5 * shift,
                    0,
                    1,
                ),
            ),
        )

    elif scenario == "missing_values":
        values = simulated["credit_score"].to_list()
        rows_to_change = rng.choice(
            row_count,
            size=change_count,
            replace=False,
        )
        for row_index in rows_to_change:
            values[int(row_index)] = None

        simulated = simulated.with_columns(
            pl.Series("credit_score", values, dtype=pl.Float64)
        )

    elif scenario == "new_category":
        values = simulated["employment_type"].to_list()
        rows_to_change = rng.choice(
            row_count,
            size=change_count,
            replace=False,
        )
        for row_index in rows_to_change:
            values[row_index] = "new_employment_type"
        simulated = simulated.with_columns(
            pl.Series("employment_type", values)
        )

    elif scenario == "correlation_change":
        income = simulated["monthly_income"].to_numpy().copy()
        credit = simulated["credit_score"].to_numpy()

        target_income = np.empty_like(income)
        target_income[np.argsort(credit)] = np.sort(income)

        values = income.copy()
        change_count = int(row_count * severity)

        if change_count > 0:
            rows_to_change = rng.choice(
                row_count,
                size=change_count,
                replace=False,
            )
            values[rows_to_change] = target_income[rows_to_change]

        simulated = simulated.with_columns(
            pl.Series("monthly_income", values)
        )

    elif scenario == "concept_drift":
        values = simulated["actual_default"].to_numpy().copy()
        rows_to_change = rng.choice(
            row_count,
            size=change_count,
            replace=False,
        )
        values[rows_to_change] = 1 - values[rows_to_change]
        simulated = simulated.with_columns(
            pl.Series("actual_default", values)
        )

    return simulated


def main() -> None:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    baseline = create_dataset(1000, seed=42, shifted=False)
    current = create_dataset(1000, seed=84, shifted=True)

    baseline.write_csv(SAMPLE_DIR / "baseline.csv")
    current.write_csv(SAMPLE_DIR / "current.csv")

    print(f"Created sample datasets in: {SAMPLE_DIR}")


if __name__ == "__main__":
    main()