import json
import os

from spark_pipeline.metrics import log_pipeline_run, log_train_step


def _read(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def test_log_pipeline_run_metrics_formulas(tmp_path):
    rec = log_pipeline_run(
        "r1",
        "batch",
        100,
        80,
        70,
        2,
        2.0,
        {"exact_duplicates_removed": 10, "near_duplicates_removed": 10},
        {"too_short": 5},
        n_quarantined=3,
        metrics_dir=str(tmp_path),
    )
    assert rec["n_quality_rejected"] == 10
    assert rec["dedup_rate"] == 0.2
    assert rec["quality_rejection_rate"] == 10 / 80
    assert rec["throughput_docs_per_sec"] == 50.0
    assert rec["n_quarantined"] == 3
    rows = _read(os.path.join(str(tmp_path), "pipeline_metrics.jsonl"))
    assert rows == [rec]


def test_quality_rejected_regression_zeroed_dedup_summary(tmp_path):
    """Old formula: n_raw - dupes - after_quality. With a zeroed dedup
    summary (the old all-filtered caller) it reported 100; correct is 80."""
    rec = log_pipeline_run("r2", "batch", 100, 80, 0, 0, 1.0, {}, {}, metrics_dir=str(tmp_path))
    assert rec["n_quality_rejected"] == 80


def test_zero_elapsed_and_empty_run_do_not_divide_by_zero(tmp_path):
    rec = log_pipeline_run("r3", "batch", 0, 0, 0, 0, 0.0, {}, {}, metrics_dir=str(tmp_path))
    assert rec["throughput_docs_per_sec"] == 0.0
    assert rec["dedup_rate"] == 0.0


def test_log_train_step_appends_jsonl(tmp_path):
    log_train_step("t1", 1, 0, 3.5, 1e-3, 100.0, metrics_dir=str(tmp_path))
    log_train_step("t1", 2, 0, 3.0, 1e-3, 110.0, metrics_dir=str(tmp_path))
    rows = _read(os.path.join(str(tmp_path), "train_metrics.jsonl"))
    assert [r["step"] for r in rows] == [1, 2]
    assert rows[1]["loss"] == 3.0
