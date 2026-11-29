from pathlib import Path

import numpy as np
import polars as pl


PROJECT_DIR = Path(__file__).resolve().parents[1]
SAMPLE_DIR = PROJECT_DIR / "data" / "sample"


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


def main() -> None:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    baseline = create_dataset(1000, seed=42, shifted=False)
    current = create_dataset(1000, seed=84, shifted=True)

    baseline.write_csv(SAMPLE_DIR / "baseline.csv")
    current.write_csv(SAMPLE_DIR / "current.csv")

    print(f"Created sample datasets in: {SAMPLE_DIR}")


if __name__ == "__main__":
    main()