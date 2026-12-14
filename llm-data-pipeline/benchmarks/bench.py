"""Repeatable micro-benchmarks for the LLM pretraining data pipeline.

Run from the project root (``llm-data-pipeline/``)::

    python benchmarks/bench.py --n 3000 --repeat 3 --json results.json

Every scenario is seeded (``random.seed(42)`` / ``torch.manual_seed(42)``)
and writes only under a fresh temporary ``PIPELINE_ROOT``, so before/after
runs are comparable and never touch ``data/``. Torch scenarios are
reported as ``n/a`` (not skipped silently) when torch is unavailable.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import tempfile
import time

# Point config at a scratch root BEFORE any project module is imported.
_TMP_ROOT = tempfile.mkdtemp(prefix="llm-pipeline-bench-")
os.environ.setdefault("PIPELINE_ROOT", _TMP_ROOT)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _timeit(fn, repeat: int) -> dict:
    samples = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        result = fn()
        samples.append(time.perf_counter() - t0)
    return {
        "samples_s": [round(s, 4) for s in samples],
        "mean_s": round(statistics.mean(samples), 4),
        "min_s": round(min(samples), 4),
        "result": result,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=3000, help="docs per scenario")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--json", default=None, help="optional output JSON path")
    args = ap.parse_args()

    random.seed(42)
    from kafka_stream.producer import emit_batch
    from spark_pipeline import pipeline_job
    from spark_pipeline.dedup import dedup_exact, dedup_near
    from spark_pipeline.quality_filter import filter_documents
    from spark_pipeline.tokenizer_utils import encode_documents, train_tokenizer

    docs = emit_batch(args.n, 0.06, 0.04)
    random.seed(42)
    docs_small = emit_batch(min(args.n, 500), 0.06, 0.04)
    texts = [d["text"] for d in docs]

    out: dict = {"n_docs": args.n, "repeat": args.repeat, "pipeline_root": _TMP_ROOT}

    out["dedup_exact"] = _timeit(lambda: len(dedup_exact(list(docs))[0]), args.repeat)
    out["dedup_near_500"] = _timeit(lambda: len(dedup_near(list(docs_small))[0]), args.repeat)
    out["quality_filter"] = _timeit(lambda: len(filter_documents(list(docs))[0]), args.repeat)

    def _tokenizer() -> int:
        tok = train_tokenizer(texts, vocab_size=2000, save_path=os.path.join(_TMP_ROOT, "tok.json"))
        return len(encode_documents(tok, list(docs[:500])))

    out["tokenizer_train_encode500"] = _timeit(_tokenizer, args.repeat)

    def _e2e() -> dict:
        run_id = f"bench-{random.randint(0, 10**9)}"
        random.seed(42)
        batch = emit_batch(args.n, 0.06, 0.04)
        pipeline_job.run_core_pipeline(batch, run_id=run_id, mode="batch")
        return {"run_id": run_id}

    e2e = _timeit(_e2e, args.repeat)
    e2e["throughput_docs_per_sec"] = round(args.n / e2e["mean_s"], 1) if e2e["mean_s"] else 0.0
    out["run_core_pipeline_e2e"] = e2e

    # Optional torch scenarios (dataset + model step).
    try:
        import torch

        from training.dataset import ShardedTokenDataset
        from training.model import TinyDecoderLM

        torch.manual_seed(42)
        ds = ShardedTokenDataset()

        def _dataset() -> int:
            return sum(1 for _ in ds)

        out["dataset_iterate_all_shards"] = _timeit(_dataset, args.repeat)

        model = TinyDecoderLM(vocab_size=2000, seq_len=512)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
        x = torch.randint(0, 2000, (8, 512))

        def _step() -> float:
            _, loss = model(x, x)
            opt.zero_grad()
            loss.backward()
            opt.step()
            return round(loss.item(), 4)

        out["model_fwd_bwd_step_bs8_seq512"] = _timeit(_step, args.repeat)
    except Exception as exc:  # noqa: BLE001 - reported, never hidden
        out["torch_scenarios"] = f"n/a: {type(exc).__name__}: {exc}"

    print(json.dumps(out, indent=2, default=str))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
