# SignalTrace

SignalTrace compares reference and current model-prediction data to identify
feature drift and changes in prediction quality.

## Features

- Compare numeric and categorical feature distributions.
- Detect numeric drift with the Kolmogorov–Smirnov test.
- Detect categorical drift with the chi-square test.
- Adjust multiple feature-test p-values with Benjamini–Hochberg.
- Compare accuracy, precision, recall, F1 score, and ROC AUC.
- Save analysis history in DuckDB.
- Track metrics and drift reports in MLflow.
- Use included synthetic sample data or upload two CSV files.

A drift flag indicates a statistical change. It does not by itself mean that a
model has failed.

## Project layout

```text
SignalTrace/
├── app.py
├── signaltrace/
│   ├── drift.py
│   ├── performance.py
│   ├── storage.py
│   ├── synthetic_data.py
│   └── tracking.py
├── data/
│   └── sample/
│       ├── baseline.csv
│       └── current.csv
├── requirements.txt
└── .gitignore