"""
Simulates a continuous stream of raw text documents arriving from multiple
upstream sources and publishes them onto a Kafka topic (each record tagged
with a synthetic source_id).

Usage:
    python -m kafka_stream.producer --rate 20 --duration 60
    python -m kafka_stream.producer --rate 20 --count 5000 --dupe-rate 0.05

If a Kafka broker isn't reachable, falls back to writing the same records as
newline-delimited JSON into data/raw/ so the rest of the pipeline can still
run in pure batch mode (see spark_pipeline/pipeline_job.py --mode batch).
"""
import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import KAFKA_BOOTSTRAP_SERVERS, KAFKA_TOPIC, RAW_DIR
from kafka_stream.sample_sources import make_document, make_near_duplicate


def get_kafka_producer():
    try:
        from kafka import KafkaProducer
        producer = KafkaProducer(
            bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
            key_serializer=lambda k: k.encode("utf-8") if k else None,
        )
        # cheap connectivity probe
        producer.bootstrap_connected()
        return producer
    except Exception as e:  # noqa: BLE001 - broker not available, fall back
        print(f"[producer] Kafka unavailable ({e!r}); falling back to local file sink.")
        return None


def emit_batch(n, dupe_rate, exact_dupe_rate):
    """Generate one batch of records, injecting near- and exact-duplicates."""
    batch = []
    recent = []
    for _ in range(n):
        if recent and random.random() < dupe_rate:
            doc = make_near_duplicate(random.choice(recent))
        elif recent and random.random() < exact_dupe_rate:
            doc = dict(random.choice(recent))
            import uuid
            doc["doc_id"] = str(uuid.uuid4())  # new id, identical text -> exact dup
        else:
            doc = make_document()
        recent.append(doc)
        if len(recent) > 50:
            recent.pop(0)
        batch.append(doc)
    return batch


def run(rate: int, duration: float | None, count: int | None, dupe_rate: float,
        exact_dupe_rate: float):
    producer = get_kafka_producer()
    fallback_path = os.path.join(RAW_DIR, f"stream_{int(time.time())}.jsonl")
    fallback_fh = None if producer else open(fallback_path, "a", encoding="utf-8")

    sent = 0
    start = time.time()
    try:
        while True:
            if count is not None and sent >= count:
                break
            if duration is not None and (time.time() - start) >= duration:
                break

            batch = emit_batch(min(rate, (count - sent) if count else rate),
                                dupe_rate, exact_dupe_rate)
            for doc in batch:
                if producer:
                    producer.send(KAFKA_TOPIC, key=doc["source_id"], value=doc)
                else:
                    fallback_fh.write(json.dumps(doc) + "\n")
            if producer:
                producer.flush()
            else:
                fallback_fh.flush()

            sent += len(batch)
            print(f"[producer] emitted {sent} documents so far "
                  f"(sink={'kafka' if producer else 'file:' + fallback_path})")
            time.sleep(1.0)
    finally:
        if producer:
            producer.close()
        if fallback_fh:
            fallback_fh.close()
    print(f"[producer] done. total emitted: {sent}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Simulate multi-source raw document stream.")
    ap.add_argument("--rate", type=int, default=20, help="documents emitted per second-tick")
    ap.add_argument("--duration", type=float, default=None, help="run for N seconds")
    ap.add_argument("--count", type=int, default=2000, help="stop after emitting N documents "
                                                              "(ignored if --duration given)")
    ap.add_argument("--dupe-rate", type=float, default=0.06, help="fraction of records that are "
                                                                   "near-duplicates of a recent doc")
    ap.add_argument("--exact-dupe-rate", type=float, default=0.04, help="fraction that are exact "
                                                                         "duplicates")
    args = ap.parse_args()
    duration = args.duration
    count = None if duration is not None else args.count
    run(args.rate, duration, count, args.dupe_rate, args.exact_dupe_rate)
