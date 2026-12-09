import duckdb
import polars as pl

from signaltrace import storage
from signaltrace.drift import compare_distributions
from signaltrace.performance import evaluate_predictions
from signaltrace.correlation import compare_correlations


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


def test_save_analysis_migrates_database_and_keeps_old_history(
    tmp_path,
    monkeypatch,
):
    database_path = tmp_path / "signaltrace_test.duckdb"
    monkeypatch.setattr(storage, "DATABASE_PATH", database_path)

    # Create the older table layout and a historical row.
    with duckdb.connect(str(database_path)) as connection:
        connection.execute(
            """
            CREATE TABLE feature_drift (
                run_id VARCHAR NOT NULL,
                feature VARCHAR NOT NULL,
                feature_type VARCHAR NOT NULL,
                test VARCHAR NOT NULL,
                statistic DOUBLE NOT NULL,
                p_value DOUBLE NOT NULL,
                adjusted_p_value DOUBLE NOT NULL,
                drift_detected BOOLEAN NOT NULL
            )
            """
        )
        connection.execute(
            """
            INSERT INTO feature_drift VALUES (
                'previous-run',
                'credit_score',
                'numeric',
                'Kolmogorov-Smirnov',
                0.0,
                1.0,
                1.0,
                FALSE
            )
            """
        )

    dataset = make_dataset()
    drift_results = compare_distributions(dataset, dataset)
    correlation_results = compare_correlations(dataset, dataset)
    performance = evaluate_predictions(dataset)

    new_run_id = storage.save_analysis(
        drift_results=drift_results,
        reference_performance=performance,
        current_performance=performance,
        reference_rows=dataset.height,
        current_rows=dataset.height,
        correlation_results=correlation_results,
    )

    recent_runs = storage.load_recent_analyses()

    assert recent_runs.height == 1
    assert recent_runs["run_id"][0] == new_run_id

    with duckdb.connect(str(database_path), read_only=True) as connection:
        columns = {
            row[1]
            for row in connection.execute(
                "PRAGMA table_info('feature_drift')"
            ).fetchall()
        }
        assert "effect_size_measure" in columns
        assert "effect_size" in columns

        old_effect_size = connection.execute(
            """
            SELECT effect_size
            FROM feature_drift
            WHERE run_id = 'previous-run'
            """
        ).fetchone()[0]
        assert old_effect_size is None

        new_rows = connection.execute(
            """
            SELECT
                effect_size_measure,
                effect_size,
                psi,
                psi_drift_detected,
                jensen_shannon_divergence,
                js_drift_detected
            FROM feature_drift
            WHERE run_id = ?
            """,
            [new_run_id],
        ).fetchall()

        saved_correlations = connection.execute(
            """
            SELECT
                feature_pair,
                absolute_change,
                p_value,
                adjusted_p_value,
                drift_detected
            FROM correlation_drift
            WHERE run_id = ?
            """,
            [new_run_id],
        ).fetchall()

    assert len(new_rows) == drift_results.height
    assert all(row[0] is not None for row in new_rows)
    assert all(row[1] is not None for row in new_rows)
    assert all(row[2] is not None for row in new_rows)
    assert all(row[3] is False for row in new_rows)
    assert all(row[4] is not None for row in new_rows)
    assert all(row[5] is False for row in new_rows)

    assert len(saved_correlations) == correlation_results.height
    assert all(row[0] for row in saved_correlations)
    assert all(row[1] == 0.0 for row in saved_correlations)
    assert all(row[2] == 1.0 for row in saved_correlations)
    assert all(row[3] == 1.0 for row in saved_correlations)
    assert all(row[4] is False for row in saved_correlations)

    correlation_history = storage.load_correlation_history()
    assert correlation_history.height == correlation_results.height