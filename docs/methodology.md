# SignalTrace Methodology

## Feature drift

SignalTrace compares each current feature with the same feature in the reference dataset.

### Numeric features

- **Kolmogorov–Smirnov (KS) test:** compares the two numeric distributions. SignalTrace reports the KS statistic, its p-value, and the KS distance as the effect-size measure.
- **Population Stability Index (PSI):** bins values using boundaries derived from reference-data quantiles, then compares the proportions in each bin.
- **Jensen–Shannon divergence:** compares the same binned distributions. Its implementation uses base-2 logarithms.

### Categorical features

- **Chi-square test:** compares category counts between the reference and current datasets. Its p-value is included in the multiple-test correction.
- **Cramér’s V:** reports the effect size for the chi-square comparison.
- **PSI and Jensen–Shannon divergence:** compare the category proportions between datasets.

### Statistical flags and thresholds

KS and chi-square p-values are adjusted together using the Benjamini–Hochberg method. The statistical `drift_detected` flag is true when the adjusted p-value is below `0.05`.

PSI and Jensen–Shannon use separate default thresholds:

- PSI: `0.20`
- Jensen–Shannon divergence: `0.10`

These values are starting points, not universal rules. They can be changed in `signaltrace/drift.py` and should be chosen with the data and monitoring context in mind. A statistical flag or distance threshold indicates a distribution change; neither alone proves that model performance has degraded.

## Prediction quality

### Supplied predictions

When **Use predictions from CSV** is selected, SignalTrace calculates accuracy, precision, recall, F1 score, and ROC AUC from the supplied actual labels, predicted labels, and predicted probabilities.

### Trained baseline model

When **Train baseline model** is selected, SignalTrace:

1. Splits the reference dataset into a training portion and a stratified holdout portion.
2. Fits a logistic-regression pipeline on the training portion.
3. Measures reference performance on the holdout portion.
4. Measures current performance on the current dataset.
5. Logs the fitted model to MLflow when the analysis is saved.

The current dataset must include actual labels to calculate performance metrics.

## Data validation

Before analysis, SignalTrace checks required columns, numeric values, missing values, numeric ranges, binary labels, both actual outcome classes, and nonblank employment types. Invalid input is reported before statistical analysis or model evaluation.

## Simulation scenarios

SignalTrace can generate controlled examples of sudden shifts, gradual shifts, missing values, new categories, correlation changes, and concept drift. Concept-drift simulation changes some actual labels while leaving the features unchanged.

The correlation-change scenario alters relationships between features. SignalTrace detects pairwise linear correlation changes among numeric features using Pearson correlations, Fisher’s z test, and Benjamini–Hochberg correction. Pairs with constant values are skipped, and each dataset needs at least four complete rows for a pair. This detector does not capture every nonlinear or multivariate relationship change. A correlation alert alone does not mean model performance has degraded.