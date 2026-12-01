import polars as pl
import pytest

from signaltrace.performance import evaluate_predictions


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