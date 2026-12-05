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

## Project layout

```text
SignalTrace/
├── app.py
├── signaltrace/
│   ├── drift.py
│   ├── performance.py
│   ├── storage.py
│   ├── synthetic_data.py
│   ├── tracking.py
│   └── validation.py
├── data/
│   └── sample/
│       ├── baseline.csv
│       └── current.csv
├── requirements.txt
└── .gitignore