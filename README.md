# SignalTrace

SignalTrace is a local dashboard for comparing reference and current model-prediction data. It helps identify changes in feature distributions and prediction quality.

## Features

- Compare numeric and categorical feature distributions.
- Detect numeric drift using the Kolmogorov–Smirnov test, Population Stability Index (PSI), and Jensen–Shannon divergence.
- Detect categorical drift using the chi-square test, PSI, and Jensen–Shannon divergence.
- Adjust statistical-test p-values with the Benjamini–Hochberg method.
- Show KS distance and Cramér’s V effect sizes, alongside PSI and Jensen–Shannon scores.
- Flag PSI values at or above 0.20 and Jensen–Shannon values at or above 0.10 by default. These thresholds are set in `signaltrace/drift.py`.
- Compare accuracy, precision, recall, F1 score, and ROC AUC.
- Validate datasets before analysis.
- Save analysis history in DuckDB.
- Track metrics and drift reports in MLflow.
- Download analysis reports as JSON.
- Use included sample data or upload two CSV files.
- Simulate sudden and gradual shifts, missing values, new categories, correlation changes, and concept drift.
- Train a logistic-regression baseline model, evaluate it on held-out reference data and current data, and track it in MLflow.
- Detect pairwise numeric correlation drift using Fisher’s z test with Benjamini–Hochberg correction.

A drift flag indicates a statistically significant change based on the adjusted p-value. It does not, by itself, mean the model has failed. Drift magnitude describes the size of the distribution difference and should be interpreted alongside the feature and use case.

## Requirements

- Python
- The packages listed in `requirements.txt`

## Setup on Windows

Open PowerShell in the project folder:

```powershell
cd D:\SignalTrace
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run the dashboard

From `D:\SignalTrace`, run:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed in the terminal, usually `http://localhost:8501`.

To stop the dashboard, press **Ctrl+C** in the terminal.

## Input CSV columns

Both reference and current CSV files need these columns:

- `actual_default`
- `credit_score`
- `debt_to_income`
- `employment_type`
- `monthly_income`

When **Use predictions from CSV** is selected, both CSVs also need:

- `predicted_default`
- `predicted_default_probability`

The actual and predicted labels should use `0` or `1`. Predicted probabilities should be between `0` and `1`.

## Project layout

```text
SignalTrace/
├── app.py
├── data/
│   └── sample/
│       ├── baseline.csv
│       └── current.csv
├── docs/
│   ├── architecture.md
│   └── methodology.md
├── signaltrace/
│   ├── drift.py
|   ├── corrrelation.py
│   ├── performance.py
│   ├── storage.py
│   ├── synthetic_data.py
│   ├── tracking.py
│   └── validation.py
├── tests/
│   ├── test_drift.py
│   ├── test_performance.py
│   ├── test_simulation.py
│   ├── test_storage.py
│   └── test_validation.py
├── requirements.txt
└── .gitignore
```

## Technical documentation

- [Architecture](docs/architecture.md)
- [Methodology](docs/methodology.md)

DuckDB history and MLflow databases and artifacts are generated locally under `data/processed/`. They should not be committed to Git.