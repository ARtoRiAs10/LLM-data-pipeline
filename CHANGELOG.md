# Changelog

All notable changes are documented here. Format: [Keep a Changelog](https://keepachangelog.com/),
versioning: [SemVer](https://semver.org/).

## [Unreleased]
### Added
- Deployment artifacts: `Dockerfile.pipeline` (Spark batch/stream + producer,
  JDK 17) and `Dockerfile.train`, Compose `pipeline`/`train` profiles,
  Kubernetes manifests under `deploy/k8s/` (dashboard probes, pipeline/
  producer CronJobs, training Job, RWX storage), `docs/deployment.md`, and
  manifest guard tests (`tests/test_deployment_files.py`).

## [1.4.0] — 2026-12-14 (production-grade upgrade, branch `production-grade-upgrade`)

### Changed (breaking — read before upgrading)
- **License: Apache-2.0 → GNU GPL-3.0-or-later** (per maintainer instruction; `LICENSE` replaced).
- Dependencies split: `requirements.txt` is now core-only. Use
  `requirements-ml.txt` (torch), `requirements-ops.txt` (pyspark/airflow/streamlit),
  `requirements-dev.txt` (tests/lint/security). Python range pinned to 3.11–3.12.
- `config.py` no longer creates `data/` directories at import; call
  `config.ensure_dirs()` (pipeline job/producer do it for you). Env values are
  validated and fail fast.
- `run_core_pipeline` returns a summary dict (was `None`) and quarantines
  malformed records instead of raising `KeyError` (see `n_quarantined` in metrics).
- Lineage sidecars gained explicit `run_dedup_summary` / `run_quality_summary`
  keys (legacy `dedup_summary`/`quality_summary` retained, documented as run-level).

### Fixed
- Dashboard `KeyError: 'run_time'` crash whenever pipeline metrics existed.
- Metrics `n_quality_rejected` formula + zeroed dedup summary on the all-filtered path.
- `kafka-python` 2.0.2 → `>=2.3.2` (PYSEC-2026-2190/2191).
- Non-deterministic language detection (langdetect seed pinned).
- `filter_documents` doc-id collision bug; empty-text MinHash LSH poisoning.
- DAG `validate_shards` stale-shard masking; unquoted shell interpolation of `PIPELINE_ROOT`.
- Training: `--seed`, grad clipping, real epoch logging, atomic checkpoints.
- `use_container_width` → `width="stretch"` (Streamlit removed-API migration).

### Added
- Full test suite: 122 collected (unit/integration/BDD/torch/dashboard/DAG-AST),
  coverage gate 78% (full suite), ruff (E,F,I,UP,B,S) + format gates.
- CI (lint, tests 3.11/3.12, torch+coverage job, pip-audit+bandit, Docker build),
  Dependabot, pre-commit (ruff + gitleaks), `.env.example`.
- `spark_pipeline/schema.py` boundary validation/quarantine; atomic writes for
  shards/lineage/tokenizer/checkpoints; path-traversal guards (`is_safe_id`).
- Dashboard `loaders.py` extraction (malformed-line tolerant), Dockerfile
  (non-root, healthcheck), hardened docker-compose (localhost bindings, healthchecks).
- Docs: `AUDIT.md`, `BENCHMARKS.md`, `docs/owasp-checklist.md`, `docs/runbook.md`,
  dataset/model cards, ADR-0001.

## [1.3.0] — pre-upgrade (`PIPELINE_VERSION` at `ca0ba2e`)
Batch + streaming Spark pipeline, Kafka producer with file fallback, Airflow DAG,
DDP training, Streamlit dashboard. 10 unit tests.
