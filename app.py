from io import BytesIO
from pathlib import Path

import polars as pl
import streamlit as st

from signaltrace.drift import compare_distributions
from signaltrace.performance import evaluate_predictions
from signaltrace.storage import load_recent_analyses, save_analysis
from signaltrace.tracking import log_analysis


PROJECT_DIR = Path(__file__).resolve().parent
SAMPLE_DIR = PROJECT_DIR / "data" / "sample"

REQUIRED_COLUMNS = {
    "credit_score",
    "monthly_income",
    "debt_to_income",
    "employment_type",
    "predicted_default_probability",
    "predicted_default",
    "actual_default",
}

st.set_page_config(
    page_title="SignalTrace",
    page_icon="📈",
    layout="wide",
)

st.title("SignalTrace")
st.caption("Model reliability and drift monitoring")

st.markdown(
    """
    Compare a reference dataset with recent data to see how input patterns
    and prediction quality have changed.
    """
)

with st.sidebar:
    st.header("Analysis inputs")
    data_source = st.radio(
        "Dataset source",
        ["Sample data", "Upload CSV files"],
    )

    if data_source == "Upload CSV files":
        reference_file = st.file_uploader(
            "Reference dataset",
            type=["csv"],
        )
        current_file = st.file_uploader(
            "Current dataset",
            type=["csv"],
        )
        st.caption(
            "Both CSVs must contain: "
            + ", ".join(sorted(REQUIRED_COLUMNS))
        )

if data_source == "Sample data":
    try:
        baseline = pl.read_csv(SAMPLE_DIR / "baseline.csv")
        current = pl.read_csv(SAMPLE_DIR / "current.csv")
    except Exception as error:
        st.error(f"Could not load sample data: {error}")
        st.stop()
else:
    if reference_file is None or current_file is None:
        st.info("Upload both CSV files to start an analysis.")
        st.stop()

    try:
        baseline = pl.read_csv(BytesIO(reference_file.getvalue()))
        current = pl.read_csv(BytesIO(current_file.getvalue()))
    except Exception as error:
        st.error(f"Could not read the uploaded CSV files: {error}")
        st.stop()

missing_reference = sorted(REQUIRED_COLUMNS.difference(baseline.columns))
missing_current = sorted(REQUIRED_COLUMNS.difference(current.columns))

if missing_reference or missing_current:
    if missing_reference:
        st.error(
            "The reference dataset is missing: "
            + ", ".join(missing_reference)
        )
    if missing_current:
        st.error(
            "The current dataset is missing: "
            + ", ".join(missing_current)
        )
    st.stop()

try:
    drift_results = compare_distributions(baseline, current)
    reference_performance = evaluate_predictions(baseline)
    current_performance = evaluate_predictions(current)
except Exception as error:
    st.error(f"Could not analyze the datasets: {error}")
    st.stop()

drift_count = drift_results.filter(
    pl.col("drift_detected")
).height

reference_col, current_col, drift_col = st.columns(3)
reference_col.metric("Reference records", f"{baseline.height:,}")
current_col.metric("Current records", f"{current.height:,}")
drift_col.metric(
    "Features with detected drift",
    f"{drift_count} / {drift_results.height}",
)

st.subheader("Feature drift results")
st.caption(
    "A drift flag uses an adjusted p-value below 0.05. "
    "It signals a statistical change; it does not by itself mean the model failed."
)
st.dataframe(drift_results, use_container_width=True)

st.subheader("Prediction quality")
st.caption(
    "Current scores are shown below, with the change from the reference dataset. "
    "A positive change means the metric increased."
)

metric_labels = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1_score": "F1 score",
    "roc_auc": "ROC AUC",
}

metric_columns = st.columns(len(metric_labels))

for column, (metric_name, label) in zip(
    metric_columns,
    metric_labels.items(),
):
    reference_value = reference_performance[metric_name]
    current_value = current_performance[metric_name]

    column.metric(
        label,
        f"{current_value:.1%}",
        delta=f"{current_value - reference_value:+.1%}",
    )

if st.button("Save this analysis to history"):
    st.session_state.pop("last_mlflow_run_id", None)

    try:
        run_id = save_analysis(
            drift_results=drift_results,
            reference_performance=reference_performance,
            current_performance=current_performance,
            reference_rows=baseline.height,
            current_rows=current.height,
        )
        st.session_state["last_saved_run_id"] = run_id
    except Exception as error:
        st.error(f"Could not save this analysis to DuckDB: {error}")
    else:
        try:
            mlflow_run_id = log_analysis(
                signaltrace_run_id=run_id,
                data_source=data_source,
                reference_performance=reference_performance,
                current_performance=current_performance,
                drift_results=drift_results,
                reference_rows=baseline.height,
                current_rows=current.height,
            )
            st.session_state["last_mlflow_run_id"] = mlflow_run_id
        except Exception as error:
            st.warning(
                f"Saved to DuckDB, but MLflow tracking failed: {error}"
            )

last_saved_run_id = st.session_state.get("last_saved_run_id")
if last_saved_run_id:
    st.success(f"Analysis saved to DuckDB. Run ID: {last_saved_run_id}")

last_mlflow_run_id = st.session_state.get("last_mlflow_run_id")
if last_mlflow_run_id:
    st.caption(f"MLflow run ID: {last_mlflow_run_id}")

st.subheader("Current data preview")
st.dataframe(current.head(10), use_container_width=True)

st.subheader("Recent analysis runs")

try:
    recent_analyses = load_recent_analyses()

    if recent_analyses.is_empty():
        st.info("No saved analysis runs yet.")
    else:
        st.dataframe(recent_analyses, use_container_width=True)
except Exception as error:
    st.error(f"Could not load analysis history: {error}")