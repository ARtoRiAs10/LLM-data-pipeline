# Runbook — top failure modes

## 1. `FileNotFoundError: No raw JSONL files found`
No producer run yet. Generate data first:
`python scripts/generate_sample_data.py --n 3000` or let
`python -m kafka_stream.producer` fall back to `data/raw/stream_*.jsonl`.
In Airflow this surfaces from `check_raw_data_available`.

## 2. Pipeline runs but produces zero shards
Check `data/metrics/pipeline_metrics.jsonl`: `n_quarantined` (schema rejects —
see `quarantine:*` reasons), `n_quality_rejected` + `reject_reason_counts`
(quality rejects), `dedup_rate`. An all-filtered run still logs real counts
(fixed in 1.4.0). Common cause: `MIN_DOC_CHARS` vs. your corpus, or
`ALLOWED_LANGUAGES` not containing your corpus language.

## 3. Kafka unavailable in streaming mode
The producer automatically falls back to file sink (`data/raw/stream_*.jsonl`)
and prints the reason. For a real broker: `docker compose up -d` then create
topic `raw-documents` (README). Note compose uses `PLAINTEXT://localhost` —
production brokers need SASL_SSL overrides via `KAFKA_BOOTSTRAP_SERVERS`.

## 4. Stale/corrupt tokenizer or checkpoint
Writes are atomic (tmp + rename): a leftover `*.tmp` file means a crash
mid-write; delete it and rerun. If token ids exceed vocab at training time,
your shards were written under a different tokenizer — retrain with
`train_tokenizer` and re-shard (ids are not portable across tokenizers).

## 5. Training fails with embedding index errors / OOM
Token ids must be `< vocab_size` of the loaded tokenizer and sequence length
`<= SEQ_LEN` (now a clear `ValueError`). For OOM: lower `--batch-size` or
`--d-model`; the dataset streams parquet batches (no full-shard materialisation).

## Backfill / replay
Batch mode re-reads all of `data/raw/`; rerunning with the same `run_id`
atomically overwrites that run's shards (idempotent). New runs accumulate
shards — delete old `data/shards/shard-<old-run>-*` explicitly when you
change pipeline config, or the training dataset will read stale+fresh shards
together. The Airflow `validate_shards` task checks per-shard lineage sidecars.

## Rollback
Pin the previous tag (`git checkout v1.3.0` equivalent commit) and reinstall
the single-file `requirements.txt` from that commit. Data on disk
(shards/lineage/metrics JSONL) is forward-compatible: 1.4.0 lineage adds keys,
metrics adds `n_quarantined` — older dashboards ignore unknown keys.
