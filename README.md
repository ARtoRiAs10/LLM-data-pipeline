# LLM Pretraining Data Infrastructure

A runnable, small-scale version of the data-engineering stack that real LLM
pretraining teams spend most of their time on: continuous multi-source
ingestion, large-scale dedup/quality-filter/tokenize/shard processing,
orchestration, lineage tracking, distributed training, and observability.
The model architecture itself (`training/model.py`) is intentionally the
smallest, least interesting piece of this repo - that's the point.

```
raw docs (Kafka, multi-source) --> Spark pipeline --> sharded Parquet --> DDP training
                                    (dedup, filter,        (tokenized,        |
                                     tokenize, shard)     lineage-tagged)     v
                                                                     loss curves, checkpoints
        all stages orchestrated by an Airflow DAG; every stage logs metrics
        the Streamlit dashboard reads live
```

## Directory structure

```
llm-data-pipeline/
├── config.py                     # single source of truth for paths/thresholds/versions
├── requirements.txt
├── docker-compose.yml            # optional local Kafka broker (for true streaming mode)
├── pytest.ini
│
├── kafka_stream/
│   ├── sample_sources.py         # synthetic multi-source document generator (tags source_id)
│   └── producer.py                # streams docs onto a Kafka topic (or falls back to files)
│
├── spark_pipeline/
│   ├── dedup.py                   # exact hash dedup + MinHash/LSH near-dup dedup
│   ├── quality_filter.py          # length/language/heuristic/pseudo-perplexity filter
│   ├── tokenizer_utils.py         # trains/loads a local BPE tokenizer
│   ├── lineage.py                 # builds per-shard provenance metadata
│   ├── metrics.py                 # appends run metrics to JSONL logs (dashboard reads these)
│   └── pipeline_job.py            # the Spark job itself: batch OR streaming ingestion
│
├── airflow_dags/
│   └── llm_pretraining_dag.py     # ingest -> spark pipeline -> validate -> train
│
├── training/
│   ├── model.py                   # small decoder-only Transformer LM
│   ├── dataset.py                 # IterableDataset reading directly from Parquet shards
│   └── train_ddp.py               # torchrun-launchable DDP training entrypoint
│
├── dashboard/
│   └── app.py                     # Streamlit dashboard - reads live pipeline/training logs
│
├── scripts/
│   └── generate_sample_data.py    # quick way to populate data/raw/ without a Kafka broker
│
├── tests/
│   ├── test_dedup.py
│   ├── test_quality_filter.py
│   ├── test_tokenizer.py
│   └── test_dag_structure.py      # validates DAG shape (no cycles, correct deps) - no execution
│
└── data/                          # created at runtime: raw/ processed/ shards/ metrics/ ...
```

## How each requirement maps to code

| Requirement | Where |
|---|---|
| Kafka topic, multi-source, `source_id` tagging | `kafka_stream/sample_sources.py`, `kafka_stream/producer.py` |
| Spark job, batch **or** streaming | `spark_pipeline/pipeline_job.py` (`--mode batch` / `--mode stream`) |
| Exact dedup | `spark_pipeline/dedup.py::dedup_exact` |
| Near-dup dedup (MinHash/LSH) | `spark_pipeline/dedup.py::dedup_near` (uses `datasketch`) |
| Quality filtering (length, language, heuristic, pseudo-perplexity) | `spark_pipeline/quality_filter.py` |
| Tokenization | `spark_pipeline/tokenizer_utils.py` (local BPE via `tokenizers`) |
| Sharded Parquet output sized for streaming into training | `pipeline_job.py::run_core_pipeline` (`DOCS_PER_SHARD` in `config.py`) |
| Airflow DAG: ingest → dedupe → filter → tokenize → shard → train | `airflow_dags/llm_pretraining_dag.py` |
| Training job launched from the DAG, reading shards directly | DAG's `launch_training_job` task → `training/train_ddp.py` → `training/dataset.py` |
| Data lineage per shard | `spark_pipeline/lineage.py` (`*.lineage.json` sidecar per shard) |
| Unit tests per stage | `tests/test_dedup.py`, `tests/test_quality_filter.py`, `tests/test_tokenizer.py` |
| DAG structure integration test (no cycles, correct deps, no execution) | `tests/test_dag_structure.py` |
| Dashboard: throughput, dedup rate, rejection rate, loss curves, live | `dashboard/app.py` (reads `data/metrics/*.jsonl` + `data/shards/*.lineage.json`) |
