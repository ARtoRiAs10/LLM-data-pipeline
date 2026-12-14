import json
import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

from training.train_ddp import is_distributed, seed_everything  # noqa: E402


def test_seed_everything_is_reproducible():
    seed_everything(123)
    a = torch.rand(3)
    seed_everything(123)
    b = torch.rand(3)
    assert torch.equal(a, b)


def test_is_distributed_false_in_plain_pytest():
    assert is_distributed() is False


def test_train_ddp_smoke_runs_and_checkpoints(tmp_path, isolated_dirs):
    """Real (tiny) training run as a subprocess against isolated data dirs,
    with PIPELINE_ROOT pointing at the tmp root so config resolves there."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from spark_pipeline.tokenizer_utils import train_tokenizer

    texts = [
        "the quick brown fox jumps over the lazy dog " * 3,
        "distributed systems and consensus protocols explained " * 3,
    ] * 10
    tok = train_tokenizer(
        texts,
        vocab_size=200,
        save_path=os.path.join(isolated_dirs["tokenizer"], "bpe_tokenizer.json"),
    )
    vocab = tok.get_vocab_size()
    ids = [(i % max(vocab - 5, 1)) for i in range(1200)]
    table = pa.table({"token_ids": [ids[:600], ids[600:]]})
    pq.write_table(table, os.path.join(isolated_dirs["shards"], "shard-smoke.parquet"))

    env = {**os.environ, "PIPELINE_ROOT": isolated_dirs["root"]}
    proj = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "training.train_ddp",
            "--steps",
            "2",
            "--batch-size",
            "2",
            "--d-model",
            "64",
            "--n-layers",
            "1",
            "--n-heads",
            "4",
            "--log-every",
            "1",
            "--seed",
            "3",
            "--run-id",
            "smoke1",
        ],
        cwd=proj,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    ckpts = os.listdir(isolated_dirs["checkpoints"])
    assert any(c.startswith("smoke1") and c.endswith(".pt") for c in ckpts), ckpts
    assert not any(c.endswith(".tmp") for c in ckpts)
    metrics = os.path.join(isolated_dirs["metrics"], "train_metrics.jsonl")
    rows = [json.loads(x) for x in open(metrics)]
    assert [r["step"] for r in rows] == [1, 2]
