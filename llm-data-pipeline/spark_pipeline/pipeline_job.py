"""
Main PySpark job for the LLM pretraining data pipeline.

Supports two ingestion modes:
  --mode batch   : reads accumulated raw JSONL files from data/raw/ (or a
                   given --input-path) as a bounded Spark DataFrame.
  --mode stream  : reads from the Kafka topic via Spark Structured Streaming
                   (spark-sql-kafka-0-10 connector) and processes each
                   micro-batch through the exact same dedup -> quality ->
                   tokenize -> shard logic via foreachBatch.

Both modes funnel into `process_partition_batch`, which is where the actual
dedup/quality/tokenize functions (spark_pipeline.dedup / quality_filter /
tokenizer_utils) run - this keeps the heavy per-document logic identical
regardless of how data arrived, and keeps it independently unit-testable
outside of Spark.

Run:
    spark-submit spark_pipeline/pipeline_job.py --mode batch
    spark-submit --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1 \
        spark_pipeline/pipeline_job.py --mode stream --stream-duration 60
"""
import argparse
import glob
import json
import os
import sys
import time
import uuid

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    RAW_DIR, SHARDS_DIR, KAFKA_BOOTSTRAP_SERVERS, KAFKA_TOPIC,
    DOCS_PER_SHARD, PIPELINE_VERSION,
)
from spark_pipeline.dedup import dedup_documents
from spark_pipeline.quality_filter import filter_documents
from spark_pipeline.tokenizer_utils import load_or_train_tokenizer, encode_documents, TOKENIZER_PATH
from spark_pipeline.lineage import build_shard_lineage, write_lineage
from spark_pipeline.metrics import log_pipeline_run


def get_spark_session(app_name="llm-pretraining-pipeline"):
    from pyspark.sql import SparkSession
    return (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )


def read_batch_raw(spark, input_path: str):
    """Read accumulated raw JSONL documents from disk as a Spark DataFrame."""
    pattern = os.path.join(input_path, "*.jsonl")
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError(f"No raw JSONL files found under {input_path}")
    return spark.read.json(files)


def read_stream_raw(spark):
    """Read the raw document stream from Kafka via Structured Streaming."""
    from pyspark.sql.functions import from_json, col
    from pyspark.sql.types import StructType, StructField, StringType, DoubleType

    schema = StructType([
        StructField("doc_id", StringType()),
        StructField("source_id", StringType()),
        StructField("text", StringType()),
        StructField("ingested_at", DoubleType()),
    ])

    raw = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP_SERVERS)
        .option("subscribe", KAFKA_TOPIC)
        .option("startingOffsets", "earliest")
        .load()
    )
    parsed = raw.select(from_json(col("value").cast("string"), schema).alias("d")).select("d.*")
    return parsed


def run_core_pipeline(docs: list[dict], run_id: str, mode: str):
    """
    The actual pipeline logic, shared by batch and streaming code paths.
    docs: list of {"doc_id", "source_id", "text", "ingested_at"}
    Writes sharded parquet + lineage sidecars, logs metrics.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    t0 = time.time()
    n_raw = len(docs)
    if n_raw == 0:
        print(f"[pipeline:{run_id}] no documents to process, skipping.")
        return

    # --- 1. Deduplication (exact + near via MinHash/LSH) ---
    deduped_docs, dedup_audit = dedup_documents(docs)
    n_after_dedup = len(deduped_docs)

    # --- 2. Quality filtering ---
    filtered_docs, quality_audit = filter_documents(deduped_docs)
    n_after_quality = len(filtered_docs)

    if n_after_quality == 0:
        print(f"[pipeline:{run_id}] all documents filtered out, nothing to shard.")
        log_pipeline_run(run_id, mode, n_raw, n_after_dedup, n_after_quality, 0,
                          time.time() - t0, {"exact_duplicates_removed": 0,
                                              "near_duplicates_removed": 0}, {})
        return

    # --- 3. Tokenization ---
    tokenizer = load_or_train_tokenizer(texts=[d["text"] for d in filtered_docs],
                                         path=TOKENIZER_PATH)
    tokenized_docs = encode_documents(tokenizer, filtered_docs)

    # --- 4. Sharding to Parquet (streaming-friendly chunk size) ---
    n_shards = 0
    for i in range(0, len(tokenized_docs), DOCS_PER_SHARD):
        chunk = tokenized_docs[i:i + DOCS_PER_SHARD]
        shard_id = f"shard-{run_id}-{i // DOCS_PER_SHARD:05d}"

        table = pa.table({
            "doc_id": [d["doc_id"] for d in chunk],
            "source_id": [d["source_id"] for d in chunk],
            "token_ids": [d["token_ids"] for d in chunk],
            "n_tokens": [d["n_tokens"] for d in chunk],
            "pipeline_version": [PIPELINE_VERSION] * len(chunk),
            "run_id": [run_id] * len(chunk),
        })
        shard_path = os.path.join(SHARDS_DIR, f"{shard_id}.parquet")
        pq.write_table(table, shard_path)

        lineage = build_shard_lineage(shard_id, run_id, chunk, dedup_audit, quality_audit)
        write_lineage(lineage, SHARDS_DIR)
        n_shards += 1

    elapsed = time.time() - t0
    from collections import Counter
    reject_reason_counts = Counter(r for v in quality_audit if not v.passed for r in v.reasons)
    dedup_removed = [r for r in dedup_audit if r.is_duplicate]
    dedup_summary = {
        "exact_duplicates_removed": sum(1 for r in dedup_removed if r.dup_type == "exact"),
        "near_duplicates_removed": sum(1 for r in dedup_removed if r.dup_type == "near"),
    }
    log_pipeline_run(run_id, mode, n_raw, n_after_dedup, n_after_quality, n_shards,
                      elapsed, dedup_summary, dict(reject_reason_counts))

    print(f"[pipeline:{run_id}] done. raw={n_raw} after_dedup={n_after_dedup} "
          f"after_quality={n_after_quality} shards={n_shards} elapsed={elapsed:.2f}s")


def run_batch(input_path: str):
    spark = get_spark_session()
    df = read_batch_raw(spark, input_path)
    docs = [row.asDict() for row in df.collect()]
    spark.stop()
    run_id = f"batch-{uuid.uuid4().hex[:8]}"
    run_core_pipeline(docs, run_id, mode="batch")


def run_stream(duration_seconds: float):
    spark = get_spark_session()
    parsed = read_stream_raw(spark)

    def foreach_batch(batch_df, batch_id):
        docs = [row.asDict() for row in batch_df.collect()]
        run_id = f"stream-{batch_id}-{uuid.uuid4().hex[:6]}"
        run_core_pipeline(docs, run_id, mode="stream")

    query = (
        parsed.writeStream
        .foreachBatch(foreach_batch)
        .trigger(processingTime="10 seconds")
        .start()
    )
    query.awaitTermination(timeout=duration_seconds)
    query.stop()
    spark.stop()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="LLM pretraining data pipeline (Spark).")
    ap.add_argument("--mode", choices=["batch", "stream"], default="batch")
    ap.add_argument("--input-path", default=RAW_DIR, help="batch mode: directory of raw *.jsonl")
    ap.add_argument("--stream-duration", type=float, default=60,
                     help="stream mode: seconds to run before stopping")
    args = ap.parse_args()

    if args.mode == "batch":
        run_batch(args.input_path)
    else:
        run_stream(args.stream_duration)
