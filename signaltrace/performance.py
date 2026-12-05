import polars as pl
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = [
    "credit_score",
    "monthly_income",
    "debt_to_income",
]
CATEGORICAL_FEATURES = ["employment_type"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def _calculate_metrics(
    actual,
    predicted,
    probability,
) -> dict[str, float]:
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


def evaluate_predictions(data: pl.DataFrame) -> dict[str, float]:
    """Evaluate prediction columns already present in a dataset."""
    actual = data["actual_default"].to_numpy()
    predicted = data["predicted_default"].to_numpy()
    probability = data["predicted_default_probability"].to_numpy()

    return _calculate_metrics(actual, predicted, probability)


def evaluate_model(model: Pipeline, data: pl.DataFrame) -> dict[str, float]:
    """Evaluate a trained model against actual labels in a dataset."""
    features = data.select(FEATURE_COLUMNS).to_pandas()
    actual = data["actual_default"].to_numpy()

    predicted = model.predict(features)
    probability = model.predict_proba(features)[:, 1]

    return _calculate_metrics(actual, predicted, probability)


def train_baseline_model(
    reference: pl.DataFrame,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[Pipeline, dict[str, float]]:
    """Train a baseline logistic-regression model on reference data.

    The returned metrics are measured on a stratified holdout from the
    reference dataset, not on the rows used to fit the model.
    """
    if reference.is_empty():
        raise ValueError("Cannot train a model with an empty reference dataset.")

    labels = reference["actual_default"].to_numpy()

    if len(set(labels)) < 2:
        raise ValueError("Training needs both actual outcome classes.")

    class_counts = {
        label: int((labels == label).sum())
        for label in set(labels)
    }
    if min(class_counts.values()) < 2:
        raise ValueError(
            "Training needs at least two reference rows from each outcome class."
        )

    features = reference.select(FEATURE_COLUMNS).to_pandas()

    train_features, holdout_features, train_labels, holdout_labels = (
        train_test_split(
            features,
            labels,
            test_size=test_size,
            random_state=random_state,
            stratify=labels,
        )
    )

    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )

    model.fit(train_features, train_labels)

    holdout_predictions = model.predict(holdout_features)
    holdout_probabilities = model.predict_proba(holdout_features)[:, 1]

    metrics = _calculate_metrics(
        holdout_labels,
        holdout_predictions,
        holdout_probabilities,
    )

    return model, metrics