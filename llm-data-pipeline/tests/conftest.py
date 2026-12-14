import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture()
def isolated_dirs(tmp_path, monkeypatch):
    """Point every pipeline module at a throwaway root under tmp_path."""
    root = tmp_path / "pipeline-root"
    dirs = {}
    for name in ("raw", "processed", "shards", "metrics", "tokenizer", "checkpoints"):
        d = root / "data" / name
        d.mkdir(parents=True)
        dirs[name] = str(d)

    import config
    from spark_pipeline import metrics as metrics_mod
    from spark_pipeline import pipeline_job, tokenizer_utils

    monkeypatch.setattr(config, "METRICS_DIR", dirs["metrics"])
    monkeypatch.setattr(
        metrics_mod,
        "PIPELINE_METRICS_PATH",
        os.path.join(dirs["metrics"], "pipeline_metrics.jsonl"),
    )
    monkeypatch.setattr(
        metrics_mod, "TRAIN_METRICS_PATH", os.path.join(dirs["metrics"], "train_metrics.jsonl")
    )
    monkeypatch.setattr(pipeline_job, "SHARDS_DIR", dirs["shards"])
    monkeypatch.setattr(
        pipeline_job, "TOKENIZER_PATH", os.path.join(dirs["tokenizer"], "bpe_tokenizer.json")
    )
    monkeypatch.setattr(
        tokenizer_utils, "TOKENIZER_PATH", os.path.join(dirs["tokenizer"], "bpe_tokenizer.json")
    )
    return {"root": str(root), **dirs}
