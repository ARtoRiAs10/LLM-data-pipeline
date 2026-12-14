# LLM Pretraining Data Pipeline — production-grade

A runnable, small-scale version of the data-engineering stack real LLM
pretraining teams spend most of their time on: continuous multi-source
ingestion (Kafka), large-scale dedup / quality-filter / tokenize / shard
processing (Spark), orchestration (Airflow), per-shard lineage, DDP training
reading shards directly, and a live Streamlit dashboard. The model itself is
intentionally the smallest piece — the point is the data infrastructure.

**Upgraded to production grade in 1.4.0** (branch `production-grade-upgrade`):
validated config, boundary schema validation with quarantine, atomic outputs,
deterministic quality filtering, fixed metrics/dashboard bugs, hardened
Docker/Airflow, CI with lint/coverage/security gates, and a 122-test
unit + integration + BDD suite. Detection, findings and evidence:
[AUDIT.md](AUDIT.md). License: **GNU GPL-3.0-or-later** (changed from Apache-2.0 in 1.4.0).

```
raw docs (Kafka, multi-source) --> Spark pipeline --> sharded Parquet --> DDP training
                                    (dedup, filter,        (tokenized,        |
                                     tokenize, shard)     lineage-tagged)     v
                                                                     loss curves, checkpoints
        orchestrated by Airflow; every stage logs metrics the dashboard reads live
```

Application code lives in [`llm-data-pipeline/`](llm-data-pipeline/README.md)
(full runbook: setup, batch/streaming modes, DAG, dashboard); automation and
project docs live at the root.

## Quick start (clean clone, no Kafka/Spark/GPU needed)

```bash
git clone https://github.com/ARtoRiAs10/LLM-data-pipeline.git
cd LLM-data-pipeline/llm-data-pipeline
python3 -m venv .venv && source .venv/bin/activate   # Python 3.11–3.12
pip install -r requirements.txt                      # core deps only
python scripts/generate_sample_data.py --n 3000      # raw docs -> data/raw/
python -c "from kafka_stream.producer import emit_batch; \
  from spark_pipeline.pipeline_job import run_core_pipeline; \
  run_core_pipeline(emit_batch(2000, 0.06, 0.04, seed=42), run_id='local001', mode='batch')"
ls data/shards/                                      # shard-*.parquet + *.lineage.json
```

Optional extras: `requirements-ml.txt` (torch training), `requirements-ops.txt`
(pyspark/airflow/streamlit), `requirements-dev.txt` (tests/lint/security).

## Deployment

Docker images for every component (dashboard service, Spark pipeline +
producer job, training job), Compose profiles, and Kubernetes manifests
under [`deploy/k8s/`](deploy/k8s/) — build/push/apply steps, GPU notes, and
rollback in [docs/deployment.md](docs/deployment.md). The **dashboard alone**
also deploys to Streamlit Community Cloud / Hugging Face Spaces /
Render / Fly.io (repo-root `requirements.txt` + `.streamlit/config.toml`
are wired for that; the pipeline/training jobs need a server/cluster).

## Configuration

One validated entry point: `config.py` (`load_config()` — invalid env values
fail fast naming the variable; importing it has no filesystem side effects).
Copy `.env.example` to `.env`; key knobs: `PIPELINE_ROOT` (data root, must
exist), `KAFKA_BOOTSTRAP_SERVERS`, `KAFKA_TOPIC`, quality thresholds
(`MIN_DOC_CHARS`, `ALLOWED_LANGUAGES`, …), `DOCS_PER_SHARD`, `SEQ_LEN`.

## Tests, lint, benchmarks

```bash
cd llm-data-pipeline
pip install -r requirements-dev.txt
ruff check . && ruff format --check .
python -m pytest -q                                # 133 collected (unit + BDD + integration)
python -m pytest --cov -q                        # coverage gate 78% (full suite with torch)
python benchmarks/bench.py --n 2000 --repeat 3   # reproducible micro-benchmarks
```

CI (`.github/workflows/ci.yml`) runs exactly these gates — lint/format,
tests on Python 3.11 + 3.12, a torch job enforcing the coverage gate,
`pip-audit` + `bandit`, and a Docker build of the dashboard. The Airflow
DagBag test still skips cleanly without Airflow installed; an AST-level DAG
test guards task wiring in the default suite.

## Benchmark results (before → after the production upgrade)

Full method, caveats and per-scenario table: [BENCHMARKS.md](BENCHMARKS.md)
(raw data: `llm-data-pipeline/benchmarks/before.json` / `after.json`).
Machine: Python 3.12.3, seeded corpus (n=2000, repeat=3, identical outputs
where the scenario is deterministic).

| Metric | Before (1.3.0) | After (1.4.0) | Improvement |
|---|---|---|---|
| Tests | 10 passed / 1 skipped (11 collected) | **132 passed / 1 skipped (133 collected)** | +122 tests |
| Application-code coverage | 30.5% | **83.5%** (CI gate 78%) | +53.0 pp |
| Ruff findings | 22 (default rules) | **0** (E,F,I,UP,B,S) | −100% under stricter rules |
| Core pipeline e2e throughput | 230.5 docs/s | **252.8 docs/s** | +9.7% |
| Quality filter (2000 docs) | 6.92 s | **5.27 s** | −23.9% |
| Near-dedup (500 docs) | 0.93 s | **0.71 s** | −23.8% |
| pip-audit (core deps) | 4 advisories (`kafka-python` 2.0.2) | **0** | fixed |
| CI | none | full matrix + security + Docker | new |

## What improved (X improved Y by doing Z)

| X (before) | Improved Y (after) | By doing Z |
|---|---|---|
| Dashboard crashed `KeyError: 'run_time'` whenever metrics existed | Dashboard renders with real data (AppTest smoke incl. seeded metrics) | Sorting before selecting display columns + extracting testable `dashboard/loaders.py` |
| Malformed Kafka/JSONL record crashed the whole pipeline run (`KeyError`) | Bad records quarantined with reasons, counted in metrics, run continues | Boundary schema validation in `spark_pipeline/schema.py` (OWASP input validation) |
| `n_quality_rejected` metric wrong; all-filtered runs logged zeroed dedup counts | Metrics reconcile (`n_after_dedup − n_after_quality`, real dedup summary) | Formula fix in `metrics.py`/`pipeline_job.py` + regression tests |
| Quality verdicts flaky run-to-run (langdetect entropy-seeded PRNG) | Deterministic verdicts | `DetectorFactory.seed = 0` (+ input cap to 2000 chars → faster: −23.9%) |
| `filter_documents` kept/dropped wrong docs on duplicate `doc_id` | Correct positional verdicts | `zip(..., strict=True)` mapping + regression test |
| Crash mid-write left truncated Parquet/tokenizer/checkpoint | Atomic outputs, no partial artifacts | tmp-file + `os.replace` writes in all four paths |
| `run_id`/`shard_id` flowed into paths unsanitised; `$PIPELINE_ROOT` interpolated unquoted into shell | Traversal/shell-injection closed | `is_safe_id` guards + `shlex.quote` in the DAG (+ AST regression test) |
| `config.py` mkdir-on-import, silently accepted nonsense env | Fail-fast typed config, zero import side effects | `load_config()` validation + `ensure_dirs()` |
| Dataset loaded whole shards into memory | Streaming parquet reads, identical windows (−18.5% bench time) | `ParquetFile.iter_batches` with rolling window buffer |
| Training unseeded, epoch always logged 0, no grad clipping, `assert`-based validation | Reproducible, honestly-logged, bounded training | `--seed/--grad-clip`, real epoch counter, `ValueError` validation |
| Producer irreproducible, unbounded, unacked Kafka sends | Seeded corpora, validated args, `acks=all` + bounded retries/timeouts | Injectable `random.Random`, CLI validation |
| Lineage "per-shard" dedup/quality numbers were run totals | Honest `run_*` keys (legacy keys kept, documented) | Explicit run-level keys in sidecars |
| `kafka-python==2.0.2` (2 pip-audit advisories) | 0 known vulnerabilities in core deps | Pin `>=2.3.2` (tested 3.0.13) |
| Coverage 30.5%, tests 10, no CI/lint gates | 83.5% coverage, 122 tests, CI lint+test+security+Docker | TDD+BDD suite over every module, pyproject/ruff/coverage gates, Dependabot, pre-commit |
| Ports bound to all interfaces, no healthchecks, container as root | Localhost-only bindings, healthchecks, non-root dashboard image | Hardened compose + Dockerfile |

## Security (OWASP)

Full checklist with evidence per control: [docs/owasp-checklist.md](docs/owasp-checklist.md).
Highlights: untrusted-input schema/quarantine boundary, input-size cap,
path-traversal + shell-injection guards, atomic outputs, localhost-only infra
ports, non-root container, pip-audit/bandit/gitleaks gates, no secrets in repo
(`.env.example` placeholders only). Known tracked item: Airflow 2.9.3 /
PySpark 3.5.1 major upgrades need a live-infra validation run.
Reporting: [SECURITY.md](SECURITY.md).

## Docs

- [llm-data-pipeline/README.md](llm-data-pipeline/README.md) — detailed runbook (batch/streaming, DAG, training, dashboard)
- [AUDIT.md](AUDIT.md) — detection evidence, P0/P1/P2 findings, fixes, assumptions, not-tested list
- [BENCHMARKS.md](BENCHMARKS.md) — before/after benchmark method and tables
- [docs/deployment.md](docs/deployment.md) · [docs/hosting.md](docs/hosting.md) (platforms compared + where to get shared storage: S3/GCS/R2/B2/MinIO buckets mounted at `PIPELINE_ROOT`) · [docs/owasp-checklist.md](docs/owasp-checklist.md) · [docs/runbook.md](docs/runbook.md) · [docs/dataset-card.md](docs/dataset-card.md) · [docs/model-card.md](docs/model-card.md) · [docs/adr/](docs/adr/)
- [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) · [CHANGELOG.md](CHANGELOG.md)

License: GNU GPL-3.0-or-later (see [LICENSE](LICENSE)).
