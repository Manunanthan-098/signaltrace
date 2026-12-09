# SignalTrace Architecture

## Purpose

SignalTrace compares a reference dataset with current or simulated data. It reports feature-distribution changes, evaluates prediction quality, stores analysis history, and tracks trained models and runs in MLflow.

## Data flow

1. **Choose the data source:** use included sample data, simulate drift, or upload reference and current CSV files.
2. **Validate the datasets:** check required columns, types, ranges, labels, and missing values.
3. **Compare features:** use KS for numeric distributions, chi-square for categorical distributions, PSI and Jensen–Shannon divergence for distribution distances, and pairwise Pearson correlations with Fisher’s z tests for numeric relationship changes. Apply Benjamini–Hochberg correction to the statistical-test p-values.
4. **Evaluate prediction quality:** use existing CSV predictions or train a logistic-regression baseline on the reference data. The baseline is evaluated on a holdout split; current performance is measured on the current dataset.
5. **Show results:** display feature drift scores, performance metrics, and historical trends in Streamlit.
6. **Save the analysis:** store run metrics and feature results in DuckDB and log metrics, reports, and trained models to MLflow.

## Main components

| Component | Responsibility |
| --- | --- |
| `app.py` | Streamlit user interface and analysis workflow |
| `signaltrace/validation.py` | Dataset schema and value validation |
| `signaltrace/drift.py` | Feature distribution comparisons and drift scores |
| `signaltrace/correlation.py` | Pairwise numeric correlation comparison |
| `signaltrace/performance.py` | Baseline model training and prediction metrics |
| `signaltrace/synthetic_data.py` | Sample dataset creation and drift scenario simulation |
| `signaltrace/storage.py` | DuckDB analysis history |
| `signaltrace/tracking.py` | MLflow run, metric, report, and model logging |

## Local storage

- DuckDB history: `data/processed/signaltrace.duckdb`
- MLflow tracking database: `data/processed/mlflow.db`
- MLflow artifacts: `data/processed/mlflow_artifacts/`

Generated databases and model artifacts are local runtime data. They should not be committed to Git.

## Important interpretation

A statistically significant distribution change does not automatically mean model quality has decreased. Review drift scores together with current performance, data quality, and the use case.