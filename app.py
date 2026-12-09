import json
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import polars as pl
import streamlit as st

from signaltrace.drift import compare_distributions
from signaltrace.correlation import compare_correlations
from signaltrace.performance import (
    evaluate_model,
    evaluate_predictions,
    train_baseline_model,
)
from signaltrace.storage import (
    load_correlation_history,
    load_drift_history,
    load_recent_analyses,
    save_analysis,
)
from signaltrace.tracking import log_analysis
from signaltrace.validation import (
    BASE_REQUIRED_COLUMNS,
    REQUIRED_COLUMNS,
    validate_dataset,
)
from signaltrace.synthetic_data import DRIFT_SCENARIOS, simulate_drift


PROJECT_DIR = Path(__file__).resolve().parent
SAMPLE_DIR = PROJECT_DIR / "data" / "sample"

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
        ["Sample data", "Drift simulation", "Upload CSV files"],
    )

    prediction_mode = st.radio(
        "Prediction workflow",
        ["Use predictions from CSV", "Train baseline model"],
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
        columns_needed = (
            BASE_REQUIRED_COLUMNS
            if prediction_mode == "Train baseline model"
            else REQUIRED_COLUMNS
        )
        st.caption(
            "Both CSVs must contain: "
            + ", ".join(sorted(columns_needed))
        )

    elif data_source == "Drift simulation":
        scenario_labels = {
            "sudden_shift": "Sudden feature shift",
            "gradual_shift": "Gradual feature shift",
            "missing_values": "Missing values",
            "new_category": "New category",
            "correlation_change": "Correlation change",
            "concept_drift": "Concept drift (label relationship change)",
        }
        simulation_scenario = st.selectbox(
            "Simulation scenario",
            DRIFT_SCENARIOS,
            format_func=lambda value: scenario_labels[value],
        )
        simulation_severity = st.slider(
            "Severity",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.1,
        )
        simulation_seed = st.number_input(
            "Random seed",
            min_value=0,
            value=123,
            step=1,
        )

if data_source == "Sample data":
    try:
        baseline = pl.read_csv(SAMPLE_DIR / "baseline.csv")
        current = pl.read_csv(SAMPLE_DIR / "current.csv")
    except Exception as error:
        st.error(f"Could not load sample data: {error}")
        st.stop()

elif data_source == "Drift simulation":
    try:
        baseline = pl.read_csv(SAMPLE_DIR / "baseline.csv")
        current = simulate_drift(
            baseline,
            simulation_scenario,
            severity=simulation_severity,
            seed=simulation_seed,
        )
    except Exception as error:
        st.error(f"Could not create the drift simulation: {error}")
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

        
require_predictions = prediction_mode == "Use predictions from CSV"

baseline, reference_errors = validate_dataset(
    baseline,
    "Reference",
    require_predictions=require_predictions,
)
current, current_errors = validate_dataset(
    current,
    "Current",
    require_predictions=require_predictions,
)
validation_errors = reference_errors + current_errors

if validation_errors:
    st.error("Please fix these input data issues:")
    for error in validation_errors:
        st.write(f"- {error}")
    st.stop()

baseline_model = None

try:
    drift_results = compare_distributions(baseline, current)
    correlation_results = compare_correlations(baseline, current)

    if prediction_mode == "Train baseline model":
        baseline_model, reference_performance = train_baseline_model(baseline)
        current_performance = evaluate_model(baseline_model, current)
    else:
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
    "The statistical drift flag uses an adjusted p-value below 0.05. "
    "PSI alerts use a default threshold of 0.20, and Jensen–Shannon alerts "
    "use a default threshold of 0.10. These thresholds are configurable "
    "starting points; interpret them in the context of your data. "
    "Effect size describes the magnitude of the distribution difference."
)
st.dataframe(drift_results, use_container_width=True)

numeric_magnitudes = (
    drift_results
    .filter(pl.col("feature_type") == "numeric")
    .select("feature", "effect_size")
    .drop_nulls()
)

if not numeric_magnitudes.is_empty():
    st.subheader("Numeric drift magnitude")
    st.caption(
        "KS distance ranges from 0 to 1; larger values indicate a bigger difference."
    )
    st.bar_chart(
        numeric_magnitudes,
        x="feature",
        y="effect_size",
    )

categorical_magnitudes = (
    drift_results
    .filter(pl.col("feature_type") == "categorical")
    .select("feature", "effect_size")
    .drop_nulls()
)

if not categorical_magnitudes.is_empty():
    st.subheader("Categorical drift magnitude")
    st.caption(
        "Cramér’s V ranges from 0 to 1; larger values indicate a bigger difference."
    )
    st.bar_chart(
        categorical_magnitudes,
        x="feature",
        y="effect_size",
    )

psi_scores = (
    drift_results
    .select("feature", "psi")
    .drop_nulls()
)

if not psi_scores.is_empty():
    st.subheader("Population Stability Index (PSI)")
    st.caption(
        "PSI values at or above 0.20 trigger the default PSI drift flag."
    )
    st.bar_chart(
        psi_scores,
        x="feature",
        y="psi",
    )

js_scores = (
    drift_results
    .select("feature", "jensen_shannon_divergence")
    .drop_nulls()
)

if not js_scores.is_empty():
    st.subheader("Jensen–Shannon divergence")
    st.caption(
        "Values at or above 0.10 trigger the default Jensen–Shannon drift flag."
    )
    st.bar_chart(
        js_scores,
        x="feature",
        y="jensen_shannon_divergence",
    )

st.subheader("Feature correlation drift")

if correlation_results.is_empty():
    st.info("No usable numeric feature pairs were available for correlation comparison.")
else:
    correlation_drift_count = correlation_results.filter(
        pl.col("drift_detected")
    ).height

    if correlation_drift_count > 0:
        st.warning(
            f"Correlation drift detected in "
            f"{correlation_drift_count} feature pair(s)."
        )
    else:
        st.success("No statistically significant correlation drift detected.")

    st.dataframe(correlation_results, use_container_width=True)
    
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

report = {
    "project": "SignalTrace",
    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    "data_source": data_source,
    "reference_rows": baseline.height,
    "current_rows": current.height,
    "drift_results": drift_results.to_dicts(),
    "correlation_drift_results": correlation_results.to_dicts(),
    "reference_performance": reference_performance,
    "current_performance": current_performance,
    "performance_delta": {
        metric: current_performance[metric] - reference_performance[metric]
        for metric in reference_performance
    },
}

report_timestamp = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%SZ"
)

st.download_button(
    "Download analysis report (JSON)",
    data=json.dumps(report, indent=2),
    file_name=f"signaltrace-report-{report_timestamp}.json",
    mime="application/json",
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
            correlation_results=correlation_results,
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
                model=baseline_model,
                correlation_results=correlation_results,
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

        if recent_analyses.height >= 2:
            performance_history = recent_analyses.sort("analyzed_at").select(
                "analyzed_at",
                "current_accuracy",
                "current_precision",
                "current_recall",
                "current_f1_score",
                "current_roc_auc",
            )

            st.subheader("Historical model performance")
            st.line_chart(
                performance_history,
                x="analyzed_at",
                y=[
                    "current_accuracy",
                    "current_precision",
                    "current_recall",
                    "current_f1_score",
                    "current_roc_auc",
                ],
            )

    drift_history = load_drift_history()

    if drift_history.is_empty():
        st.info("Save analyses to build historical drift trends.")
    else:
        psi_history = (
            drift_history
            .select("analyzed_at", "feature", "psi")
            .drop_nulls()
            .sort("analyzed_at")
        )
        js_history = (
            drift_history
            .select(
                "analyzed_at",
                "feature",
                "jensen_shannon_divergence",
            )
            .drop_nulls()
            .sort("analyzed_at")
        )

        if not psi_history.is_empty():
            st.subheader("Historical PSI by feature")
            st.line_chart(
                psi_history,
                x="analyzed_at",
                y="psi",
                color="feature",
            )

        if not js_history.is_empty():
            st.subheader("Historical Jensen–Shannon divergence by feature")
            st.line_chart(
                js_history,
                x="analyzed_at",
                y="jensen_shannon_divergence",
                color="feature",
            )

        correlation_history = load_correlation_history()

        if not correlation_history.is_empty():
            st.subheader("Historical correlation changes")
            st.line_chart(
                correlation_history,
                x="analyzed_at",
                y="absolute_change",
                color="feature_pair",
            )

except Exception as error:
    st.error(f"Could not load analysis history: {error}")