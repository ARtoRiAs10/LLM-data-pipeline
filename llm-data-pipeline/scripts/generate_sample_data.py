"""
Convenience script: generates a batch of synthetic raw documents directly
into data/raw/ as JSONL, without needing a Kafka broker running. Equivalent
to letting kafka_stream/producer.py fall back to file mode, but synchronous
and instant - handy for a first local run / for the pytest fixtures.

Usage:
    python scripts/generate_sample_data.py --n 3000
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RAW_DIR
from kafka_stream.producer import emit_batch


def main(n: int, dupe_rate: float, exact_dupe_rate: float):
    docs = emit_batch(n, dupe_rate, exact_dupe_rate)
    out_path = os.path.join(RAW_DIR, "sample_batch.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d) + "\n")
    print(f"Wrote {len(docs)} synthetic raw documents to {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--dupe-rate", type=float, default=0.06)
    ap.add_argument("--exact-dupe-rate", type=float, default=0.04)
    args = ap.parse_args()
    main(args.n, args.dupe_rate, args.exact_dupe_rate)
