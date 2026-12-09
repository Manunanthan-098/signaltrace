from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import duckdb
import polars as pl


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATABASE_PATH = PROJECT_DIR / "data" / "processed" / "signaltrace.duckdb"


def save_analysis(
    drift_results: pl.DataFrame,
    reference_performance: dict[str, float],
    current_performance: dict[str, float],
    reference_rows: int,
    current_rows: int,
    correlation_results: pl.DataFrame | None = None,
) -> str:
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    run_id = str(uuid4())

    with duckdb.connect(str(DATABASE_PATH)) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS analysis_runs (
                run_id VARCHAR PRIMARY KEY,
                analyzed_at TIMESTAMPTZ NOT NULL,
                reference_rows INTEGER NOT NULL,
                current_rows INTEGER NOT NULL,
                reference_accuracy DOUBLE NOT NULL,
                reference_precision DOUBLE NOT NULL,
                reference_recall DOUBLE NOT NULL,
                reference_f1_score DOUBLE NOT NULL,
                reference_roc_auc DOUBLE NOT NULL,
                current_accuracy DOUBLE NOT NULL,
                current_precision DOUBLE NOT NULL,
                current_recall DOUBLE NOT NULL,
                current_f1_score DOUBLE NOT NULL,
                current_roc_auc DOUBLE NOT NULL
            )
            """
        )

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS feature_drift (
                run_id VARCHAR NOT NULL,
                feature VARCHAR NOT NULL,
                feature_type VARCHAR NOT NULL,
                test VARCHAR NOT NULL,
                statistic DOUBLE NOT NULL,
                effect_size_measure VARCHAR,
                effect_size DOUBLE,
                p_value DOUBLE NOT NULL,
                adjusted_p_value DOUBLE NOT NULL,
                drift_detected BOOLEAN NOT NULL,
                psi DOUBLE,
                psi_drift_detected BOOLEAN,
                jensen_shannon_divergence DOUBLE,
                js_drift_detected BOOLEAN
            )
            """
        )

        existing_columns = {
            row[1]
            for row in connection.execute(
                "PRAGMA table_info('feature_drift')"
            ).fetchall()
        }

        new_columns = {
            "effect_size_measure": "VARCHAR",
            "effect_size": "DOUBLE",
            "psi": "DOUBLE",
            "psi_drift_detected": "BOOLEAN",
            "jensen_shannon_divergence": "DOUBLE",
            "js_drift_detected": "BOOLEAN",
        }

        for column_name, column_type in new_columns.items():
            if column_name not in existing_columns:
                connection.execute(
                    f"ALTER TABLE feature_drift "
                    f"ADD COLUMN {column_name} {column_type}"
                )

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS correlation_drift (
                run_id VARCHAR NOT NULL,
                feature_pair VARCHAR NOT NULL,
                reference_correlation DOUBLE NOT NULL,
                current_correlation DOUBLE NOT NULL,
                absolute_change DOUBLE NOT NULL,
                p_value DOUBLE NOT NULL,
                adjusted_p_value DOUBLE NOT NULL,
                drift_detected BOOLEAN NOT NULL
            )
            """
        )

        connection.execute(
            """
            INSERT INTO analysis_runs VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
            """,
            [
                run_id,
                datetime.now(timezone.utc),
                reference_rows,
                current_rows,
                reference_performance["accuracy"],
                reference_performance["precision"],
                reference_performance["recall"],
                reference_performance["f1_score"],
                reference_performance["roc_auc"],
                current_performance["accuracy"],
                current_performance["precision"],
                current_performance["recall"],
                current_performance["f1_score"],
                current_performance["roc_auc"],
            ],
        )

        drift_rows = [
            (
                run_id,
                row["feature"],
                row["feature_type"],
                row["test"],
                row["statistic"],
                row.get("effect_size_measure"),
                row.get("effect_size"),
                row["p_value"],
                row["adjusted_p_value"],
                row["drift_detected"],
                row.get("psi"),
                row.get("psi_drift_detected"),
                row.get("jensen_shannon_divergence"),
                row.get("js_drift_detected"),
            )
            for row in drift_results.to_dicts()
        ]

        connection.executemany(
            """
            INSERT INTO feature_drift (
                run_id,
                feature,
                feature_type,
                test,
                statistic,
                effect_size_measure,
                effect_size,
                p_value,
                adjusted_p_value,
                drift_detected,
                psi,
                psi_drift_detected,
                jensen_shannon_divergence,
                js_drift_detected
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            drift_rows,
        )

        if correlation_results is not None and not correlation_results.is_empty():
            correlation_rows = [
                (
                    run_id,
                    row["feature_pair"],
                    row["reference_correlation"],
                    row["current_correlation"],
                    row["absolute_change"],
                    row["p_value"],
                    row["adjusted_p_value"],
                    row["drift_detected"],
                )
                for row in correlation_results.to_dicts()
            ]

            connection.executemany(
                """
                INSERT INTO correlation_drift (
                    run_id,
                    feature_pair,
                    reference_correlation,
                    current_correlation,
                    absolute_change,
                    p_value,
                    adjusted_p_value,
                    drift_detected
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                correlation_rows,
            )

    return run_id


def load_recent_analyses(limit: int = 20) -> pl.DataFrame:
    if not DATABASE_PATH.exists():
        return pl.DataFrame()

    safe_limit = max(1, min(limit, 100))

    with duckdb.connect(
        str(DATABASE_PATH),
        read_only=True,
    ) as connection:
        return connection.sql(
            f"""
            SELECT
                run_id,
                analyzed_at,
                reference_rows,
                current_rows,
                current_accuracy,
                current_precision,
                current_recall,
                current_f1_score,
                current_roc_auc
            FROM analysis_runs
            ORDER BY analyzed_at DESC
            LIMIT {safe_limit}
            """
        ).pl()


def load_drift_history(limit: int = 2000) -> pl.DataFrame:
    if not DATABASE_PATH.exists():
        return pl.DataFrame()

    safe_limit = max(1, min(limit, 10000))

    with duckdb.connect(
        str(DATABASE_PATH),
        read_only=True,
    ) as connection:
        tables = {
            row[0]
            for row in connection.execute("SHOW TABLES").fetchall()
        }

        if "analysis_runs" not in tables or "feature_drift" not in tables:
            return pl.DataFrame()

        return connection.sql(
            f"""
            SELECT
                analysis_runs.analyzed_at,
                feature_drift.run_id,
                feature_drift.feature,
                feature_drift.feature_type,
                feature_drift.effect_size,
                feature_drift.psi,
                feature_drift.jensen_shannon_divergence
            FROM feature_drift
            INNER JOIN analysis_runs
                ON feature_drift.run_id = analysis_runs.run_id
            ORDER BY analysis_runs.analyzed_at ASC
            LIMIT {safe_limit}
            """
        ).pl()


def load_correlation_history(limit: int = 2000) -> pl.DataFrame:
    if not DATABASE_PATH.exists():
        return pl.DataFrame()

    safe_limit = max(1, min(limit, 10000))

    with duckdb.connect(
        str(DATABASE_PATH),
        read_only=True,
    ) as connection:
        tables = {
            row[0]
            for row in connection.execute("SHOW TABLES").fetchall()
        }

        if "analysis_runs" not in tables or "correlation_drift" not in tables:
            return pl.DataFrame()

        return connection.sql(
            f"""
            SELECT
                analysis_runs.analyzed_at,
                correlation_drift.run_id,
                correlation_drift.feature_pair,
                correlation_drift.reference_correlation,
                correlation_drift.current_correlation,
                correlation_drift.absolute_change,
                correlation_drift.adjusted_p_value,
                correlation_drift.drift_detected
            FROM correlation_drift
            INNER JOIN analysis_runs
                ON correlation_drift.run_id = analysis_runs.run_id
            ORDER BY analysis_runs.analyzed_at ASC
            LIMIT {safe_limit}
            """
        ).pl()