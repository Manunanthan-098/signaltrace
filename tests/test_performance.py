import polars as pl
import pytest

from signaltrace.performance import (
    evaluate_model,
    evaluate_predictions,
    train_baseline_model,
)
from signaltrace.synthetic_data import create_dataset


def test_perfect_predictions_return_perfect_metrics():
    dataset = pl.DataFrame(
        {
            "actual_default": [0, 1, 0, 1],
            "predicted_default": [0, 1, 0, 1],
            "predicted_default_probability": [0.10, 0.90, 0.20, 0.80],
        }
    )

    metrics = evaluate_predictions(dataset)

    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["f1_score"] == pytest.approx(1.0)
    assert metrics["roc_auc"] == pytest.approx(1.0)

def test_baseline_model_trains_and_returns_holdout_metrics():
    reference = create_dataset(500, seed=42, shifted=False)

    model, metrics = train_baseline_model(reference)

    assert model is not None
    assert set(metrics) == {
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
    }
    assert all(0.0 <= value <= 1.0 for value in metrics.values())


def test_trained_model_can_evaluate_current_data():
    reference = create_dataset(500, seed=42, shifted=False)
    current = create_dataset(200, seed=84, shifted=True)

    model, _ = train_baseline_model(reference)
    metrics = evaluate_model(model, current)

    assert set(metrics) == {
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
    }
    assert all(0.0 <= value <= 1.0 for value in metrics.values())