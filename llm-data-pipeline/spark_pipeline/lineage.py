"""
Data lineage tracking.

Every output Parquet shard is accompanied by a JSON sidecar file recording:
  - pipeline_version         : which version of the pipeline code produced it
  - run_id                   : unique id for this pipeline execution (Airflow run)
  - source_doc_ids           : doc_id of every raw document that contributed
  - source_id_counts         : how many contributing docs came from each source_id
  - dedup_summary            : how many exact / near duplicates were removed
                                among the docs that map to this shard
  - quality_summary          : how many docs were rejected and why
  - created_at               : timestamp

This makes every shard fully traceable back to raw ingestion, which is the
property real pretraining data pipelines need for debugging data quality
issues and for compliance / takedown requests.
"""

import json
import os
import time
from collections import Counter

from config import PIPELINE_VERSION
from spark_pipeline.schema import is_safe_id


def build_shard_lineage(
    shard_id: str, run_id: str, docs_in_shard: list[dict], dedup_audit: list, quality_audit: list
) -> dict:
    source_counts = Counter(d["source_id"] for d in docs_in_shard)

    dedup_removed = [r for r in dedup_audit if r.is_duplicate]
    dedup_summary = {
        "exact_duplicates_removed": sum(1 for r in dedup_removed if r.dup_type == "exact"),
        "near_duplicates_removed": sum(1 for r in dedup_removed if r.dup_type == "near"),
    }

    quality_rejected = [v for v in quality_audit if not v.passed]
    reject_reason_counts = Counter(r for v in quality_rejected for r in v.reasons)

    quality_summary = {
        "n_rejected": len(quality_rejected),
        "reject_reason_counts": dict(reject_reason_counts),
    }
    return {
        "shard_id": shard_id,
        "run_id": run_id,
        "pipeline_version": PIPELINE_VERSION,
        "created_at": time.time(),
        "n_documents": len(docs_in_shard),
        "source_doc_ids": [d["doc_id"] for d in docs_in_shard],
        "source_id_counts": dict(source_counts),
        # Legacy keys, kept for dashboard/back-compat. NOTE: these are
        # RUN-level totals (identical on every shard of a run), not
        # shard-level counts -- see run_* keys below.
        "dedup_summary": dedup_summary,
        "quality_summary": quality_summary,
        "run_dedup_summary": dedup_summary,
        "run_quality_summary": quality_summary,
    }


def write_lineage(lineage: dict, shards_dir: str):
    # Path-traversal guard: shard_id ends up in a filesystem path, so it
    # must never contain separators or '..' (defense in depth -- the
    # pipeline derives it internally, but this is a public helper).
    shard_id = lineage["shard_id"]
    if not is_safe_id(shard_id):
        raise ValueError(f"unsafe shard_id: {shard_id!r}")
    os.makedirs(shards_dir, exist_ok=True)
    path = os.path.join(shards_dir, f"{shard_id}.lineage.json")
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(lineage, f, indent=2)
    os.replace(tmp_path, path)
    return path
