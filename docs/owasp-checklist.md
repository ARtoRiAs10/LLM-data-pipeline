# OWASP checklist — LLM Pretraining Data Pipeline

Checked 2026-12-14 against the OWASP Top 10 (2021) + ASVS-flavoured items that
apply to a batch/streaming data pipeline. Status: ✅ addressed · ⚠️ partial ·
N/A not applicable to this component. Evidence = file/test that enforces it.

## A01 — Broken Access Control
| Item | Status | Evidence |
|---|---|---|
| Dashboard/Airflow have no authn/z of their own | ⚠️ | Documented trust boundary (SECURITY.md); compose binds `127.0.0.1` only. Run behind your own auth proxy if exposed |
| Pipeline reads only paths under `PIPELINE_ROOT` + validated ids | ✅ | `is_safe_id` run/shard/doc/source guards (`spark_pipeline/schema.py`, `lineage.py`) |
| `PIPELINE_ROOT` must be an existing directory | ✅ | `config.load_config` fails fast (test_config) |

## A02 — Cryptographic Failures
| Item | Status | Evidence |
|---|---|---|
| No secrets/tokens in code or git history | ✅ | grep + gitleaks pre-commit hook; `.env` gitignored; `.env.example` placeholders only |
| No TLS in local dev stack (PLAINTEXT Kafka on localhost) | ⚠️ | Acceptable for localhost dev only; production brokers must use SASL_SSL (documented in runbook) |
| Randomness not used for security purposes | ✅ | `random` only for synthetic corpus; doc_ids via `uuid4`; bandit B311 suppressed inline with this justification |

## A03 — Injection
| Item | Status | Evidence |
|---|---|---|
| Shell injection via env-derived paths in Airflow BashOperators | ✅ | `shlex.quote(PROJECT_ROOT)` + AST regression test (`test_dag_ast.py`) |
| Spark/Kafka SQL injection surface | N/A | No SQL is built from input; records flow as typed DataFrames/JSONL |

## A04 — Insecure Design
| Item | Status | Evidence |
|---|---|---|
| Untrusted-input boundary with quarantine, not crash/silent-drop | ✅ | `spark_pipeline/schema.py` + metrics `n_quarantined` |
| Producer/consumer resource bounds (acks, retries, timeouts, rates) | ✅ | Kafka producer `acks=all`, bounded retries/timeouts; CLI arg validation |
| Idempotent, atomic outputs (no partial shards on crash) | ✅ | tmp+`os.replace` for parquet/lineage/tokenizer/checkpoint; rerun-same-run-id test |

## A05 — Security Misconfiguration
| Item | Status | Evidence |
|---|---|---|
| Infra ports exposed on all interfaces by default | ✅ | compose binds `127.0.0.1:` (Kafka, ZooKeeper, dashboard) |
| Container runs as root / no healthcheck | ✅ | Dockerfile non-root `appuser`, HEALTHCHECK, pinned `python:3.12-slim` |
| Verbose errors leaking internals | ⚠️ | Fail-fast config errors name the env var (intended for ops); no stack traces to end users (no user-facing API) |

## A06 — Vulnerable & Outdated Components
| Item | Status | Evidence |
|---|---|---|
| `kafka-python` 2.0.2 (PYSEC-2026-2190/2191) | ✅ fixed | Pin `>=2.3.2`; pip-audit core clean in CI |
| Airflow 2.9.3 / PySpark 3.5.1 (old majors) | ⚠️ tracked | pip-audit'd non-blocking in CI; upgrade needs a live-infra validation run (AUDIT P2) |
| Dependabot for pip/docker/actions | ✅ | `.github/dependabot.yml` |

## A07 — Identification & Authentication Failures
| Item | Status | Evidence |
|---|---|---|
| Auth surface in this repo | N/A | No user accounts/sessions; Airflow/dashboard auth is the deployer's (see A01) |

## A08 — Software & Data Integrity Failures
| Item | Status | Evidence |
|---|---|---|
| Untrusted deserialization (Kafka JSON, Spark JSON) | ⚠️ | JSON-only parsing (no pickle/Java deserialization of input); schema-validated before use. Spark's own job submission remains a trusted-operator action |
| CI integrity (pinned actions by major, least-privilege `permissions`) | ✅ | `actions/checkout@v4` etc.; workflow `permissions: contents: read` |
| Supply-chain scanning | ✅ | pip-audit + bandit + gitleaks in CI/pre-commit |

## A09 — Security Logging & Monitoring Failures
| Item | Status | Evidence |
|---|---|---|
| Run-level audit trail (what was processed/rejected/quarantined, from where) | ✅ | `data/metrics/*.jsonl` + per-shard lineage sidecars with source counts |
| Malformed log lines don't crash monitoring | ✅ | Dashboard loaders skip+count torn JSONL lines |
| Alerting | ⚠️ | DAG `execution_timeout` + failure retries exist; external alerting (PagerDuty etc.) is deployer scope |

## A10 — SSRF
| Item | Status | Evidence |
|---|---|---|
| Server-side requests to user-controlled URLs | N/A | No URL fetching from input anywhere in the pipeline (fully offline by design) |

## Input-size / DoS hardening (cross-cutting)
- ✅ Hard cap `MAX_DOC_CHARS` enforced at schema boundary before tokenization.
- ✅ Kafka producer emits bounded batches; Spark streaming uses timed micro-batches.
- ⚠️ Batch mode still collects the DataFrame to the driver (`pipeline_job.run_batch`) — fine at reference scale, flagged in runbook for large inputs.
