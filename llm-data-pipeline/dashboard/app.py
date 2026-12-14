"""
Streamlit dashboard for the LLM pretraining data pipeline.

Reads live from the pipeline's own logs:
  - data/metrics/pipeline_metrics.jsonl  (one record per pipeline run)
  - data/metrics/train_metrics.jsonl     (one record per logged training step)
  - data/shards/*.lineage.json           (per-shard lineage/provenance)

Nothing here is mocked - run the producer + pipeline job + training job and
these charts populate from the actual files those scripts write.

Run:
    streamlit run dashboard/app.py
"""

import os
import sys
import time

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loaders import load_jsonl, load_lineage

from config import METRICS_DIR, SHARDS_DIR

PIPELINE_METRICS_PATH = os.path.join(METRICS_DIR, "pipeline_metrics.jsonl")
TRAIN_METRICS_PATH = os.path.join(METRICS_DIR, "train_metrics.jsonl")

st.set_page_config(page_title="LLM Pretraining Data Pipeline", layout="wide")


st.title("LLM Pretraining Data Pipeline — Live Dashboard")
st.caption("All numbers below are read directly from pipeline logs / shard metadata on disk.")

# DASHBOARD_AUTO_REFRESH=0 disables the 5s rerun loop (useful for tests,
# screenshots and low-power deployments); default behaviour is unchanged.
_auto_refresh_env = os.environ.get("DASHBOARD_AUTO_REFRESH", "1").lower()
auto_refresh = st.sidebar.checkbox(
    "Auto-refresh every 5s", value=_auto_refresh_env not in ("0", "false", "no", "off")
)
if st.sidebar.button("Refresh now") or auto_refresh:
    pass  # rerun logic handled at bottom of script

pipeline_df, skipped_pipeline = load_jsonl(PIPELINE_METRICS_PATH)
if pipeline_df.empty and os.environ.get("DEMO_MODE", "").lower() == "true":
    # Streamlit Cloud demo: no backend/metrics on the host — show sample runs
    # so the dashboard layout/charts are visible. Real deploys leave this off.
    import time as _time

    _now = _time.time()
    pipeline_df = pd.DataFrame([
        {"run_id": "demo-1", "mode": "batch", "timestamp": _now - 7200,
         "n_raw_documents": 3000, "n_after_dedup": 2640, "n_after_quality_filter": 2380,
         "n_output_shards": 5, "elapsed_seconds": 11.9, "throughput_docs_per_sec": 252.0,
         "n_exact_duplicates_removed": 120, "n_near_duplicates_removed": 240,
         "dedup_rate": 0.12, "quality_rejection_rate": 0.098,
         "reject_reason_counts": {"too_short": 180, "high_perplexity": 80}},
        {"run_id": "demo-2", "mode": "batch", "timestamp": _now - 3600,
         "n_raw_documents": 3200, "n_after_dedup": 2816, "n_after_quality_filter": 2550,
         "n_output_shards": 6, "elapsed_seconds": 12.4, "throughput_docs_per_sec": 258.0,
         "n_exact_duplicates_removed": 128, "n_near_duplicates_removed": 256,
         "dedup_rate": 0.12, "quality_rejection_rate": 0.094,
         "reject_reason_counts": {"too_short": 190, "disallowed_language": 76}},
    ])
    st.info("Demo mode — showing sample pipeline runs (no live backend attached).")
train_df, skipped_train = load_jsonl(TRAIN_METRICS_PATH)
lineage_df, skipped_lineage = load_lineage(SHARDS_DIR)
skipped_total = skipped_pipeline + skipped_train + skipped_lineage
if skipped_total:
    st.warning(
        f"Skipped {skipped_total} malformed log/lineage record(s) "
        "(possibly a torn append after a crash)."
    )

# ---------------------------------------------------------------- overview
col1, col2, col3, col4 = st.columns(4)
if not pipeline_df.empty:
    total_raw = pipeline_df["n_raw_documents"].sum()
    avg_throughput = pipeline_df["throughput_docs_per_sec"].mean()
    avg_dedup_rate = pipeline_df["dedup_rate"].mean()
    avg_reject_rate = pipeline_df["quality_rejection_rate"].mean()
    col1.metric("Total raw documents processed", f"{total_raw:,}")
    col2.metric("Avg throughput (docs/sec)", f"{avg_throughput:.1f}")
    col3.metric("Avg dedup rate", f"{avg_dedup_rate:.1%}")
    col4.metric("Avg quality rejection rate", f"{avg_reject_rate:.1%}")
else:
    st.info(
        "No pipeline runs logged yet. Run `spark-submit spark_pipeline/pipeline_job.py "
        "--mode batch` (after producing some raw data) to populate this dashboard."
    )

st.divider()

# ---------------------------------------------------------------- throughput
st.subheader("Pipeline Throughput Over Runs")
if not pipeline_df.empty:
    pdf = pipeline_df.copy()
    pdf["run_time"] = pd.to_datetime(pdf["timestamp"], unit="s")
    st.line_chart(pdf.set_index("run_time")[["throughput_docs_per_sec"]])
    # BUGFIX: sort BEFORE selecting display columns -- the old code sorted
    # the selected frame by "run_time", which is not among the selected
    # columns, so the dashboard crashed with KeyError whenever any pipeline
    # metrics existed.
    pdf_sorted = pdf.sort_values("run_time", ascending=False)
    st.dataframe(
        pdf_sorted[
            [
                "run_id",
                "mode",
                "n_raw_documents",
                "n_after_dedup",
                "n_after_quality_filter",
                "n_output_shards",
                "elapsed_seconds",
                "throughput_docs_per_sec",
            ]
        ],
        width="stretch",
    )
else:
    st.write("No data yet.")

st.divider()

# ---------------------------------------------------------------- dedup + quality
col_a, col_b = st.columns(2)

with col_a:
    st.subheader("Deduplication Rate")
    if not pipeline_df.empty:
        dedup_long = pipeline_df.melt(
            id_vars=["run_id"],
            value_vars=["n_exact_duplicates_removed", "n_near_duplicates_removed"],
            var_name="dup_type",
            value_name="count",
        )
        st.bar_chart(dedup_long, x="run_id", y="count", color="dup_type")
        st.line_chart(pipeline_df.set_index("run_id")[["dedup_rate"]])
    else:
        st.write("No data yet.")

with col_b:
    st.subheader("Quality Filter Rejection Rate")
    if not pipeline_df.empty:
        st.line_chart(pipeline_df.set_index("run_id")[["quality_rejection_rate"]])
        # aggregate rejection reasons across all runs
        reason_totals = {}
        for rc in pipeline_df["reject_reason_counts"]:
            for reason, count in (rc or {}).items():
                reason_totals[reason] = reason_totals.get(reason, 0) + count
        if reason_totals:
            reason_df = pd.DataFrame(
                sorted(reason_totals.items(), key=lambda x: -x[1]),
                columns=["reason", "count"],
            )
            st.bar_chart(reason_df, x="reason", y="count")
    else:
        st.write("No data yet.")

st.divider()

# ---------------------------------------------------------------- lineage
st.subheader("Shard Lineage / Provenance")
if not lineage_df.empty:
    st.write(
        f"{len(lineage_df)} shards tracked, "
        f"pipeline versions in use: {sorted(lineage_df['pipeline_version'].unique())}"
    )
    st.dataframe(
        lineage_df[
            [
                "shard_id",
                "run_id",
                "pipeline_version",
                "n_documents",
                "source_id_counts",
                "dedup_summary",
                "quality_summary",
            ]
        ],
        width="stretch",
    )
else:
    st.write("No shards produced yet.")

st.divider()

# ---------------------------------------------------------------- training
st.subheader("Training Loss Curve")
if not train_df.empty:
    for run_id, grp in train_df.groupby("run_id"):
        st.write(f"**Run: {run_id}**")
        st.line_chart(grp.set_index("step")[["loss"]])
        st.line_chart(grp.set_index("step")[["tokens_per_sec"]])
else:
    st.write(
        "No training runs logged yet. Launch `python -m training.train_ddp` "
        "(or let the Airflow DAG's final task do it) to populate this section."
    )

if auto_refresh:
    time.sleep(5)
    st.rerun()
