# LLM Pretraining Data Infrastructure

> Production-grade upgrade (1.4.0): see the [root README](../README.md) for
> benchmark results, the X-improved-Y-by-Z table, and the OWASP checklist;
> [AUDIT.md](../AUDIT.md) for the full findings list. This page is the
> detailed runbook. License: **GNU GPL-3.0-or-later** (changed from Apache-2.0).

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
├── requirements.txt  # core deps (+ requirements-ml/-ops/-dev.txt)
├── docker-compose.yml            # optional local Kafka broker (for true streaming mode)
├── pyproject.toml  # ruff + pytest + coverage config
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

## Design notes / what's "real" vs. simplified

- **Dedup**: exact dedup hashes normalized text; near-dup dedup builds MinHash
  signatures over word shingles and uses LSH banding to avoid all-pairs
  comparison, the same approach used by CCNet/RedPajama/Dolma-style pipelines,
  just at runnable scale (`config.py` tunes shingle size / Jaccard threshold).
- **Quality filter**: real pipelines often run a KenLM/GPT2 perplexity model;
  here `pseudo_perplexity()` is a lightweight, dependency-free unigram-frequency
  proxy that still reliably separates fluent text from spam/gibberish (see
  the crafted examples in `tests/test_quality_filter.py`), combined with the
  standard length/alpha-ratio/symbol-ratio/language heuristics.
- **Tokenizer**: a BPE tokenizer trained locally from the corpus itself
  (`tokenizers` library) so the whole pipeline runs offline - no dependency on
  downloading a pretrained tokenizer/model.
- **Sharding**: each shard is a self-contained Parquet file of `DOCS_PER_SHARD`
  tokenized documents plus a JSON lineage sidecar - exactly the shape a
  streaming `IterableDataset` (`training/dataset.py`) wants to consume without
  loading the whole corpus into memory.
- **Training**: `training/model.py` is a small decoder-only Transformer
  (causal self-attention, weight-tied embeddings) - same shape as real
  pretraining models, deliberately tiny so it trains in seconds on the
  synthetic corpus. `train_ddp.py` follows the standard `torchrun` DDP
  pattern (`init_process_group` → `DistributedDataParallel` → sharded
  per-rank data loading) and works single-process too.
- **Metrics/lineage are real, not mocked**: every pipeline run and every
  logged training step appends a line to `data/metrics/*.jsonl`; the
  dashboard tails those files directly.

## Setup

Python **3.11–3.12** (the Airflow/PySpark pins in `requirements-ops.txt` do
not support 3.13). Dependencies are split — install only what you need:

```bash
cd llm-data-pipeline
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # core: producer fallback, pipeline, tokenize, tests
pip install -r requirements-ml.txt       # + torch (training/)
pip install -r requirements-ops.txt      # + pyspark, apache-airflow, streamlit
pip install -r requirements-dev.txt      # + pytest-bdd, ruff, bandit, pip-audit
cp .env.example .env                     # optional; no secrets required by design
```

Notes:
- **PySpark** needs a JDK 8/11/17 on `PATH` (not 21+). `sudo apt install openjdk-17-jdk-headless` on Debian/Ubuntu.
- **Airflow** pins dependencies tightly; if the combined install fails to
  resolve, install Airflow separately using its official constraints file
  (see the comment in `requirements-ops.txt`). Nothing else in the repo
  requires Airflow importable — every stage runs manually without it, and
  the DAG structure is also guarded by an Airflow-free AST test.
- **Torch**: CPU-only is fine for the toy corpus
  (`pip install torch --index-url https://download.pytorch.org/whl/cpu`).

## Running it end to end

### 1. Get raw documents into `data/raw/`

Fastest path (no Kafka needed):
```bash
python scripts/generate_sample_data.py --n 3000
```

Or run the real Kafka producer. Without a broker it auto-falls-back to writing
`data/raw/stream_*.jsonl`:
```bash
python -m kafka_stream.producer --rate 20 --count 3000 --dupe-rate 0.06 --exact-dupe-rate 0.04
```

To stream through an actual Kafka broker:
```bash
docker compose up -d
docker compose exec kafka kafka-topics --create --topic raw-documents \
  --bootstrap-server localhost:9092 --partitions 3 --replication-factor 1
python -m kafka_stream.producer --rate 20 --duration 120
```

### 2. Run the Spark pipeline (dedup → quality filter → tokenize → shard)

Batch mode (reads everything currently in `data/raw/`):
```bash
spark-submit spark_pipeline/pipeline_job.py --mode batch --input-path data/raw
```

Streaming mode (consumes continuously from the Kafka topic - requires step 1's
Docker Kafka broker to be running):
```bash
spark-submit \
  --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1 \
  spark_pipeline/pipeline_job.py --mode stream --stream-duration 120
```

This writes `data/shards/shard-*.parquet` + `shard-*.lineage.json`, a local
BPE tokenizer to `data/tokenizer/`, and appends a run record to
`data/metrics/pipeline_metrics.jsonl`.

> Environment without a full Spark/Java setup? The same logic is directly
> importable and testable without a SparkSession:
> ```python
> from kafka_stream.producer import emit_batch
> from spark_pipeline.pipeline_job import run_core_pipeline
> run_core_pipeline(emit_batch(2000, 0.06, 0.04), run_id="local001", mode="batch")
> ```
> This is exactly what `tests/` and local development use to validate the
> pipeline without standing up a cluster.

### 3. Train, reading directly from the shards

Single process:
```bash
python -m training.train_ddp --steps 500 --batch-size 8
```

Multi-GPU / multi-process DDP on one node:
```bash
torchrun --standalone --nproc_per_node=4 -m training.train_ddp --steps 2000
```

Loss is logged to `data/metrics/train_metrics.jsonl` and a checkpoint is saved
to `data/checkpoints/<run_id>.pt`.

### 4. Orchestrate all of the above with Airflow

```bash
export AIRFLOW_HOME=~/airflow
airflow db migrate
mkdir -p $AIRFLOW_HOME/dags
cp airflow_dags/llm_pretraining_dag.py $AIRFLOW_HOME/dags/
export PIPELINE_ROOT=$(pwd)          # so the DAG's bash tasks `cd` to this repo

airflow standalone     # starts scheduler + webserver + creates an admin user
# in the UI (http://localhost:8080) or via CLI, trigger the DAG:
airflow dags trigger llm_pretraining_pipeline
```

The DAG runs `check_raw_data_available → run_spark_pipeline → validate_shards
→ launch_training_job` in that order (see `airflow_dags/llm_pretraining_dag.py`).

### 5. Dashboard

```bash
streamlit run dashboard/app.py
```
Open the printed local URL. It shows throughput, dedup rate (exact vs. near,
with reasons), quality-filter rejection rate (with reject-reason breakdown),
per-shard lineage/provenance, and live training loss/tokens-per-sec curves -
all read directly from `data/metrics/*.jsonl` and `data/shards/*.lineage.json`,
auto-refreshing every 5 seconds as new pipeline/training runs write to those
files.

## Running the tests

```bash
pip install -r requirements-dev.txt    # + requirements-ml.txt for the torch tests
ruff check . && ruff format --check .
pytest -q                              # unit + integration + BDD (122 collected)
pytest --cov -q                        # coverage gate: 78% (full suite, torch installed)
python benchmarks/bench.py --n 2000 --repeat 3
```

- **Unit/integration** (`tests/test_*.py`): dedup, quality filter (+ guards:
  determinism, doc-id collisions, malformed docs), tokenizer, config
  validation, schema quarantine, lineage, metrics formulas, core pipeline
  end-to-end (shards + lineage + metrics), producer/sample sources
  (seeded reproducibility), dataset window semantics vs. the reference
  implementation, model shapes/validation/tiny-overfit, a real subprocess
  training smoke run, dashboard loaders + Streamlit AppTest smoke.
- **BDD** (`tests/pipeline.feature`, `tests/training.feature` via pytest-bdd):
  user-visible behaviour in Given/When/Then form — exact-dedup keeps distinct
  docs, fluent-vs-spam quality verdicts, quarantine counting, e2e shard/lineage
  output, model forward/backward, dataset windows.
- **DAG structure** (`test_dag_ast.py` + `test_dag_structure.py`): task set,
  dependency order, acyclicity, `execution_timeout`s and shell-quoting are
  checked without executing any task. The DagBag-based test needs
  `apache-airflow` installed and **skips cleanly** (1 skipped) without it.
- Torch-dependent modules skip cleanly when torch is absent
  (`pytest.importorskip`); streamlit-dependent smoke test likewise.

Raw results of the 1.4.0 before/after benchmarks are in
[`../BENCHMARKS.md`](../BENCHMARKS.md).

## Reproducibility notes (1.4.0)

- Language detection is seeded (`DetectorFactory.seed = 0`) — verdicts are
  deterministic run-to-run; detection input is capped at 2000 chars.
- Synthetic corpora are reproducible via `emit_batch(..., seed=42)` /
  `producer --seed 42` / `training --seed 42` (training also gained grad
  clipping, `--grad-clip`, and real epoch logging).
- Records failing schema validation are **quarantined** (counted in
  pipeline metrics as `n_quarantined` + `quarantine:*` reasons), never
  silently dropped and never crash the run.
- Shard/lineage/tokenizer/checkpoint writes are atomic (tmp + rename);
  rerunning the same `run_id` overwrites its shards (idempotent backfills).

## Configuration

`config.py` is the single, typed entry point (`load_config()`): import has
no filesystem side effects (call `config.ensure_dirs()`; the pipeline job
and producer do). Invalid environment values fail fast with an error naming
the variable. Every tunable — Kafka topic, paths under `PIPELINE_ROOT`
(must be an existing directory), quality thresholds, language allowlist
(`ALLOWED_LANGUAGES=en,fr`), MinHash/LSH parameters, vocab size, shard size
(`DOCS_PER_SHARD`), `SEQ_LEN`, pipeline version — is settable via env
(see `.env.example` for the list; defaults match [`config.py`](config.py)).

Dashboard: set `DASHBOARD_AUTO_REFRESH=0` to disable the 5-second auto-refresh
loop (tests, screenshots, low-power hosts). Default behaviour is unchanged.
