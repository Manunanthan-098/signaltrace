# SignalTrace

SignalTrace is a local dashboard for comparing reference and current model-prediction data. It helps identify changes in feature distributions and prediction quality.

## Features

- Compare numeric and categorical feature distributions.
- Measure numeric drift with the Kolmogorov–Smirnov test and categorical drift with the chi-square test.
- Adjust feature-test p-values with the Benjamini–Hochberg method.
- Show drift magnitude with KS distance for numeric features and Cramér’s V for categorical features. These scores range from 0 to 1; larger values indicate a greater distribution difference.
- Compare accuracy, precision, recall, F1 score, and ROC AUC.
- Validate datasets before analysis.
- Save analysis history in DuckDB.
- Track metrics and drift reports in MLflow.
- Download an analysis report as JSON.
- Use the included sample data or upload two CSV files.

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