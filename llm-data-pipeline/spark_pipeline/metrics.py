"""
Pipeline metrics logger. Every pipeline run appends one JSON line to
data/metrics/pipeline_metrics.jsonl. The Streamlit dashboard tails this file
directly (no mocked numbers) to show throughput, dedup rate, and rejection
rate over time. train_ddp.py similarly appends to train_metrics.jsonl.
"""
import json
import os
import time

from config import METRICS_DIR

PIPELINE_METRICS_PATH = os.path.join(METRICS_DIR, "pipeline_metrics.jsonl")
TRAIN_METRICS_PATH = os.path.join(METRICS_DIR, "train_metrics.jsonl")


def _append_jsonl(path: str, record: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def log_pipeline_run(run_id: str, mode: str, n_raw: int, n_after_dedup: int,
                      n_after_quality: int, n_shards: int, elapsed_seconds: float,
                      dedup_summary: dict, reject_reason_counts: dict):
    n_exact_removed = dedup_summary.get("exact_duplicates_removed", 0)
    n_near_removed = dedup_summary.get("near_duplicates_removed", 0)
    n_dupe_removed = n_exact_removed + n_near_removed

    record = {
        "run_id": run_id,
        "mode": mode,
        "timestamp": time.time(),
        "n_raw_documents": n_raw,
        "n_after_dedup": n_after_dedup,
        "n_after_quality_filter": n_after_quality,
        "n_output_shards": n_shards,
        "elapsed_seconds": elapsed_seconds,
        "throughput_docs_per_sec": (n_raw / elapsed_seconds) if elapsed_seconds > 0 else 0.0,
        "n_exact_duplicates_removed": n_exact_removed,
        "n_near_duplicates_removed": n_near_removed,
        "dedup_rate": (n_dupe_removed / n_raw) if n_raw else 0.0,
        "n_quality_rejected": n_raw - n_dupe_removed - n_after_quality
                               if n_raw else 0,
        "quality_rejection_rate": ((n_after_dedup - n_after_quality) / n_after_dedup)
                                   if n_after_dedup else 0.0,
        "reject_reason_counts": reject_reason_counts,
    }
    _append_jsonl(PIPELINE_METRICS_PATH, record)
    return record


def log_train_step(run_id: str, step: int, epoch: int, loss: float, lr: float,
                    tokens_per_sec: float):
    record = {
        "run_id": run_id,
        "timestamp": time.time(),
        "step": step,
        "epoch": epoch,
        "loss": loss,
        "lr": lr,
        "tokens_per_sec": tokens_per_sec,
    }
    _append_jsonl(TRAIN_METRICS_PATH, record)
    return record
