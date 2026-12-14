"""
Airflow DAG orchestrating the full LLM pretraining data flow:

    check_raw_data_available
            |
            v
      run_spark_pipeline   (dedup -> quality filter -> tokenize -> shard, batch mode)
            |
            v
      validate_shards      (sanity-check output before spending compute on training)
            |
            v
      launch_training_job  (torchrun train_ddp.py, reads directly from shards)

Each task is a thin BashOperator/PythonOperator wrapper around the modules in
spark_pipeline/ and training/, so the DAG file itself stays declarative and
the actual logic remains independently unit-testable.

Drop this file into your Airflow $AIRFLOW_HOME/dags/ folder (or symlink it).
"""

from __future__ import annotations

import os
import shlex
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator

PROJECT_ROOT = os.environ.get(
    "PIPELINE_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

default_args = {
    "owner": "data-eng",
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
    # Bound every task: a wedged Spark/Kafka/torchrun must fail loudly
    # instead of holding a worker forever.
    "execution_timeout": timedelta(hours=2),
}


def _check_raw_data_available(**context):
    import glob

    raw_dir = os.path.join(PROJECT_ROOT, "data", "raw")
    files = glob.glob(os.path.join(raw_dir, "*.jsonl"))
    if not files:
        raise FileNotFoundError(
            f"No raw documents found in {raw_dir}. Run the Kafka producer "
            f"(kafka_stream/producer.py) or its file fallback first."
        )
    total_lines = 0
    for f in files:
        with open(f, encoding="utf-8") as fh:
            total_lines += sum(1 for _ in fh)
    print(f"Found {len(files)} raw files, {total_lines} raw documents.")


def _validate_shards(**context):
    import glob

    shards_dir = os.path.join(PROJECT_ROOT, "data", "shards")
    shard_files = glob.glob(os.path.join(shards_dir, "*.parquet"))
    lineage_files = glob.glob(os.path.join(shards_dir, "*.lineage.json"))
    if not shard_files:
        raise RuntimeError("Pipeline produced zero shards - failing before training.")
    # Per-shard matching, not just counts: stale shards from an earlier run
    # must not be able to mask a missing sidecar for a shard from this run.
    lineage_stems = {os.path.basename(f)[: -len(".lineage.json")] for f in lineage_files}
    missing = [
        os.path.basename(f)
        for f in shard_files
        if os.path.basename(f)[: -len(".parquet")] not in lineage_stems
    ]
    if missing:
        raise RuntimeError(f"Missing lineage metadata for shards: {missing}")
    print(f"Validated {len(shard_files)} shards, each with a lineage sidecar.")


with DAG(
    dag_id="llm_pretraining_pipeline",
    description="Ingest -> dedup -> quality filter -> tokenize -> shard -> train",
    default_args=default_args,
    schedule=None,  # trigger manually or via producer completion / sensor in prod
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["llm", "pretraining", "data-pipeline"],
) as dag:
    check_raw_data_available = PythonOperator(
        task_id="check_raw_data_available",
        python_callable=_check_raw_data_available,
    )

    # shlex.quote: PROJECT_ROOT comes from the environment and is
    # interpolated into a shell command -- quote it so a path containing
    # spaces/metacharacters cannot break out into arbitrary commands.
    quoted_root = shlex.quote(PROJECT_ROOT)
    run_spark_pipeline = BashOperator(
        task_id="run_spark_pipeline",
        bash_command=(
            f"cd {quoted_root} && "
            f"spark-submit spark_pipeline/pipeline_job.py --mode batch "
            f"--input-path {quoted_root}/data/raw"
        ),
        execution_timeout=timedelta(hours=2),
    )

    validate_shards = PythonOperator(
        task_id="validate_shards",
        python_callable=_validate_shards,
    )

    launch_training_job = BashOperator(
        task_id="launch_training_job",
        bash_command=(
            f"cd {quoted_root} && "
            f"torchrun --standalone --nproc_per_node=1 -m training.train_ddp "
            f"--steps 500 --batch-size 8"
        ),
        execution_timeout=timedelta(hours=4),
    )

    check_raw_data_available >> run_spark_pipeline >> validate_shards >> launch_training_job
