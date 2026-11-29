import polars as pl
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_predictions(data: pl.DataFrame) -> dict[str, float]:
    actual = data["actual_default"].to_numpy()
    predicted = data["predicted_default"].to_numpy()
    probability = data["predicted_default_probability"].to_numpy()

    if len(actual) == 0:
        raise ValueError("There are no prediction records to evaluate.")

    if len(set(actual)) < 2:
        raise ValueError("ROC AUC needs both actual outcome classes.")

    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(
            precision_score(actual, predicted, zero_division=0)
        ),
        "recall": float(
            recall_score(actual, predicted, zero_division=0)
        ),
        "f1_score": float(
            f1_score(actual, predicted, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(actual, probability)),
    }