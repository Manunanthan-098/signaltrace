from pathlib import Path

import mlflow
import mlflow.sklearn
import polars as pl


PROJECT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
TRACKING_DB_PATH = PROCESSED_DIR / "mlflow.db"
ARTIFACTS_PATH = PROCESSED_DIR / "mlflow_artifacts"
EXPERIMENT_NAME = "SignalTrace"


def log_analysis(
    signaltrace_run_id: str,
    data_source: str,
    reference_performance: dict[str, float],
    current_performance: dict[str, float],
    drift_results: pl.DataFrame,
    reference_rows: int,
    current_rows: int,
    model=None,
    correlation_results: pl.DataFrame | None = None,
) -> str:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_PATH.mkdir(parents=True, exist_ok=True)

    tracking_uri = f"sqlite:///{TRACKING_DB_PATH.as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)

    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        mlflow.create_experiment(
            EXPERIMENT_NAME,
            artifact_location=ARTIFACTS_PATH.as_uri(),
        )

    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(
        run_name=f"analysis-{signaltrace_run_id[:8]}"
    ) as active_run:
        mlflow.set_tag("signaltrace_run_id", signaltrace_run_id)

        mlflow.log_params(
            {
                "data_source": data_source,
                "reference_rows": reference_rows,
                "current_rows": current_rows,
                "numeric_drift_test": "Kolmogorov-Smirnov",
                "categorical_drift_test": "Chi-square",
                "p_value_correction": "Benjamini-Hochberg",
                "correlation_test": "Pearson correlation difference (Fisher z)",
                "model_trained": model is not None,
            }
        )

        metrics = {}

        for name, value in reference_performance.items():
            metrics[f"reference_{name}"] = float(value)

        for name, value in current_performance.items():
            metrics[f"current_{name}"] = float(value)
            metrics[f"{name}_delta"] = float(
                value - reference_performance[name]
            )

        metrics["features_drifted"] = float(
            drift_results.filter(pl.col("drift_detected")).height
        )
        metrics["features_checked"] = float(drift_results.height)

        if correlation_results is not None:
            metrics["correlation_pairs_checked"] = float(
                correlation_results.height
            )
            metrics["correlation_pairs_drifted"] = float(
                correlation_results.filter(
                    pl.col("drift_detected")
                ).height
            )

        mlflow.log_metrics(metrics)
        mlflow.log_dict(
            {"features": drift_results.to_dicts()},
            "feature_drift.json",
        )

        if correlation_results is not None:
            mlflow.log_dict(
                {"feature_pairs": correlation_results.to_dicts()},
                "correlation_drift.json",
            )

        if model is not None:
            mlflow.sklearn.log_model(
                model,
                name="baseline_model",
            )

        return active_run.info.run_id