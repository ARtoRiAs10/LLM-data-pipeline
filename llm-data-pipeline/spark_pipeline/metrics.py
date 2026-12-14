"""Pipeline metrics logger (JSONL append, dashboard tails these files)."""

from __future__ import annotations

import json
import os
import time

import config as _config_module


def _metrics_dir() -> str:
    # Resolved at call time so tests / PIPELINE_ROOT overrides take effect.
    return _config_module.METRICS_DIR


def _append_jsonl(path: str, record: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # fsync-free append is fine for metrics; records are single-line JSON.
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def pipeline_metrics_path(metrics_dir: str | None = None) -> str:
    return os.path.join(metrics_dir or _metrics_dir(), "pipeline_metrics.jsonl")


def train_metrics_path(metrics_dir: str | None = None) -> str:
    return os.path.join(metrics_dir or _metrics_dir(), "train_metrics.jsonl")


# Legacy module-level paths (kept for importers); functions below resolve
# the directory at call time via pipeline_metrics_path().
PIPELINE_METRICS_PATH = pipeline_metrics_path()
TRAIN_METRICS_PATH = train_metrics_path()


def log_pipeline_run(
    run_id: str,
    mode: str,
    n_raw: int,
    n_after_dedup: int,
    n_after_quality: int,
    n_shards: int,
    elapsed_seconds: float,
    dedup_summary: dict,
    reject_reason_counts: dict,
    n_quarantined: int = 0,
    metrics_dir: str | None = None,
):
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
        # FIX (was: n_raw - dupes - n_after_quality, which double-counted
        # quarantined/invalid docs and went wrong when callers passed a
        # zeroed dedup summary): quality rejects are exactly the docs that
        # survived dedup but not quality filtering.
        "n_quality_rejected": max(n_after_dedup - n_after_quality, 0),
        "quality_rejection_rate": ((n_after_dedup - n_after_quality) / n_after_dedup)
        if n_after_dedup
        else 0.0,
        "n_quarantined": n_quarantined,
        "reject_reason_counts": reject_reason_counts,
    }
    _append_jsonl(pipeline_metrics_path(metrics_dir), record)
    return record


def log_train_step(
    run_id: str,
    step: int,
    epoch: int,
    loss: float,
    lr: float,
    tokens_per_sec: float,
    metrics_dir: str | None = None,
):
    record = {
        "run_id": run_id,
        "timestamp": time.time(),
        "step": step,
        "epoch": epoch,
        "loss": loss,
        "lr": lr,
        "tokens_per_sec": tokens_per_sec,
    }
    _append_jsonl(train_metrics_path(metrics_dir), record)
    return record
