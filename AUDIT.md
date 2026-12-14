# Audit — LLM Pretraining Data Pipeline (production-grade upgrade, 2026-12-14)

## Detection (SKILL.md Phase 0)

**Primary: Big data / data engineering (Module E)** — PySpark batch + Structured
Streaming job, Kafka ingestion, Airflow DAG, Parquet shards, lineage sidecars.
Evidence: `spark_pipeline/pipeline_job.py`, `kafka_stream/`, `airflow_dags/`,
`docker-compose.yml` (Kafka/ZooKeeper).

**Secondary: AI/ML (Module C)** — tiny decoder-only LM training (DDP) reading
the shards. Evidence: `training/model.py`, `training/dataset.py`,
`training/train_ddp.py`.

**Supporting: dashboard (Streamlit)** — `dashboard/app.py` reads metrics/lineage
files. Not a web app: no auth surface of its own in the original design.

Code layout preserved: application code lives in `llm-data-pipeline/`; repo-level
automation/docs at root (smallest safe change per SKILL.md principle 3).

## Assumptions (user unreachable during the run; defaults per SKILL.md 0.4)

- Goal: production-grade, runnable small-scale reference pipeline (not a hosted service).
- No new paid dependencies; no feature add-ons (no payments/i18n/UI redesign).
- License: **GNU GPL-3.0-or-later**, per explicit user instruction (replaces the
  previous Apache-2.0 LICENSE; see CHANGELOG). No other license in the repo changed.
- `SKILL.md` (the skill brief in the caretaker repo) is not copied into or committed
  to this repo; root `.gitignore` also ignores any local `SKILL.md`.

## Baseline (before, Python 3.12.3, commit `ca0ba2e`)

| Check | Result |
|---|---|
| `pytest -q` | 10 passed, 1 skipped (DAG structure module, no Airflow) |
| Coverage (`--cov=.`) | 38% total incl. test files; **30.5% of application code** (188/617 stmts) |
| `ruff check .` (default rules, no config) | 22 errors |
| Micro-benchmarks | see BENCHMARKS.md (`benchmarks/before.json`) |
| CI | none (no workflows, no pyproject, `pytest.ini` only) |
| Secrets scan | no credentials found in tree/history grep; no `.env` committed |

## Findings and fixes

### P0 — security / correctness

| # | Finding | Fix |
|---|---|---|
| 1 | Dashboard crashed with `KeyError: 'run_time'` whenever pipeline metrics existed (sorted a column-selected frame by a non-selected column) — the app's main path was broken | Sort before selecting columns (`dashboard/app.py`); AppTest smoke test added |
| 2 | `kafka-python==2.0.2` vulnerable: PYSEC-2026-2190, PYSEC-2026-2191 (pip-audit) | Pin `kafka-python>=2.3.2` (tested import/API with 3.0.13); pip-audit clean |
| 3 | Untrusted raw records (Kafka/JSONL) crashed the whole run (`KeyError` in quality/dedup stages); no input size cap before downstream work | Boundary schema validation + quarantine with reasons, counted in metrics (`spark_pipeline/schema.py`, OWASP input-validation) |
| 4 | Path traversal: `run_id`/`shard_id` flowed into filesystem paths unsanitised | `is_safe_id` guard in pipeline job + lineage writer (rejects `..`, separators) |
| 5 | Airflow `BashOperator` commands interpolated `$PIPELINE_ROOT` into a shell string unquoted | `shlex.quote(PROJECT_ROOT)` + AST regression test |
| 6 | Metrics `n_quality_rejected` formula wrong (double-counted; all-filtered branch logged a zeroed dedup summary) | `n_after_dedup - n_after_quality`; real dedup summary passed; regression tests |

### P1 — reliability / quality

| # | Finding | Fix |
|---|---|---|
| 7 | `config.py` created data dirs at import and accepted any env values silently | Typed validated `Config` (fail-fast named errors), no import side effects, explicit `ensure_dirs()` |
| 8 | Non-deterministic quality verdicts: langdetect PRNG unseeded | `DetectorFactory.seed = 0`; determinism test |
| 9 | `filter_documents` matched verdicts by `doc_id` set — wrong docs kept/dropped on id collision | Positional (zip strict) verdict mapping + regression test |
| 10 | Partial/corrupt outputs on crash: shard Parquet, lineage JSON, tokenizer, checkpoint written in place | Atomic tmp+`os.replace` writes in all four paths |
| 11 | `dedup_near` inserted empty-text MinHash signatures into LSH (later empty docs flagged as near-dups of it) | Empty-shingle guard; quality filter owns the rejection reason |
| 12 | Dataset materialised whole shards (`pq.read_table`) despite "streaming" claim | `ParquetFile.iter_batches` streaming reader, window semantics preserved + equivalence test |
| 13 | Training: no seed, no grad clipping, epoch always logged as 0, `pad_id or 0` bug pattern, empty-dataset `StopIteration`→`RuntimeError` in py3.7+ | `--seed`, `--grad-clip 1.0`, real epoch counter, explicit None check, guarded re-iteration |
| 14 | Model validation via `assert` (vanishes under `python -O`); overlong sequences hit embedding `IndexError` | `ValueError` validation for shapes/hyperparameters |
| 15 | Lineage per-shard dedup/quality summaries were actually run totals (misleading) | Explicit `run_*` keys added; legacy keys documented as run-level |
| 16 | Producer: unseeded RNG (irreproducible corpora), unbounded rates, Kafka producer with no acks/timeouts | Injectable seeded RNG, validated CLI/rates, `acks="all"`, bounded retries/timeouts |
| 17 | DAG `validate_shards` passed on stale shards (count comparison only); no task timeouts; file handles leaked (`open` in loop) | Per-shard lineage stem matching, `execution_timeout`, context managers |
| 18 | Dashboard loaders crashed on a torn/malformed JSONL line; loader code untestable inside the Streamlit script | Extracted `dashboard/loaders.py` (skip+count malformed), AppTest smoke test, `DASHBOARD_AUTO_REFRESH=0` opt-out |
| 19 | No CI, lint config, type/coverage gates, lockfile discipline (`>=` everywhere, one mega-requirements with Airflow+torch+Spark) | Root CI (lint/format, tests 3.11/3.12, torch job with coverage gate, pip-audit+bandit, Docker build), Dependabot, pre-commit, split requirements (core/ml/ops/dev), pyproject |
| 20 | `docker-compose` Kafka/ZooKeeper ports bound to all interfaces; no healthchecks | `127.0.0.1:` bindings, healthchecks, dashboard service (profile) with non-root Dockerfile + healthcheck |

### P2 — polish (done) / tracked (not done)

Done: `.env.example`, `SECURITY.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, runbook,
dataset/model cards, ADR-0001, OWASP checklist (`docs/owasp-checklist.md`),
`use_container_width` → `width="stretch"` (removed-API migration).
Deployment artifacts (added after the initial audit pass, still on this
branch): `Dockerfile.pipeline` (JDK 17 + PySpark, `MODE=batch|stream|producer`),
`Dockerfile.train`, Compose `pipeline`/`train` profiles, and `deploy/k8s/`
manifests guarded by `tests/test_deployment_files.py` — see
`docs/deployment.md`. Tracked follow-ups (need live infra to verify): Airflow
2.9.3→3.x and pyspark 3.5.1→4.x major upgrades, live-broker Kafka integration
test, Spark-on-cluster/k8s smoke run, Java 17 runtime in CI (sandbox Java is
25, which Spark 3.5 does not support).

## Not tested / honest limits

- No live Kafka broker, Spark cluster, Airflow scheduler, GPU, or `torchrun`
  multi-process run in this sandbox. Producer fallback-file path and the
  Spark-free core pipeline are covered by tests instead.
- Docker **image build** could not reach PyPI from this sandbox (pip inside
  the container: "versions: none"); `docker buildx --check` passes and CI
  builds the image on GitHub-hosted runners.
- Dashboard verified via Streamlit `AppTest` (incl. with seeded metrics data),
  not a browser session.

## Gates after the upgrade

lint **ok** (ruff, expanded rule set) | format **ok** | tests **ok**
(128 collected: 127 passed, 1 skipped) | coverage **83.5%** app code
(gate 78, full suite with torch) | pip-audit core **clean** |
bandit **0 high/medium** | build/run: core pipeline e2e + training smoke **ok**,
Docker build **not verifiable in sandbox** (see above).
