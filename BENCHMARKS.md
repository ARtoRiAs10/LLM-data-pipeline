# Benchmarks — before/after production upgrade

Reproduce: `cd llm-data-pipeline && python benchmarks/bench.py --n 2000 --repeat 3 --json out.json`
Results are committed as `benchmarks/before.json` (pre-upgrade code, commit
`ca0ba2e`) and `benchmarks/after.json` (this upgrade). Same machine, same
seeded corpus, Python 3.12.3, torch 2.15.0+cpu. Every scenario writes only
under a fresh temporary `PIPELINE_ROOT`.

## Headline metrics

| Metric | Before | After | Δ |
|---|---|---|---|
| Tests (collected) | 11 (10 passed, 1 skipped) | 122 (121 passed, 1 skipped) | +111 tests, DAG-skip preserved (no Airflow) |
| Application-code coverage | 30.5% (188/617 stmts) | **83.5%** (743/890 stmts, gate 78%) | +53.0 pp |
| Ruff findings (default rules before / E,F,I,UP,B,S after) | 22 | **0** | −100% under a *stricter* ruleset |
| pip-audit (core requirements) | 4 advisories (`kafka-python` 2.0.2) | **0** | fixed by pin upgrade |
| Bandit | not run | 0 high / 0 medium (2 low, justified inline) | new gate |
| Core pipeline e2e throughput (2000 docs) | 230.5 docs/s | **252.8 docs/s** | +9.7% (mean time −8.8%) |
| CI | none | lint+format, py3.11/3.12 tests, torch job (coverage gate), security, Docker build | new |

## Micro-benchmarks (`bench.py`, n=2000, repeat=3, mean of 3)

| Scenario | Before | After | Δ time | Same result? |
|---|---|---|---|---|
| `dedup_exact` (2000 docs) | 0.0703 s | 0.0785 s | +11.7% (noise-level; 70 ms abs.) | yes (1784 kept) |
| `dedup_near` (500 docs) | 0.9251 s | 0.7052 s | **−23.8%** | 413→419 kept: empty-text docs now correctly pass through to the quality filter instead of being LSH-dropped |
| `quality_filter` (2000 docs) | 6.9208 s | 5.2650 s | **−23.9%** | yes (1840 kept) |
| tokenizer train + encode 500 | 0.4171 s | 0.3365 s | −19.3% | yes |
| `run_core_pipeline` e2e (2000 docs) | 8.6765 s (230.5 docs/s) | 7.9111 s (**252.8 docs/s**) | −8.8% | yes (same run semantics) |
| dataset iterate all shards | 0.0976 s | 0.0795 s | −18.5% | yes (702 windows) |
| model fwd+bwd step (bs8×seq512) | 2.8102 s | 2.7063 s | −3.7% | loss identical (6.6184) |

Notes: quality-filter speedup comes from seeding + capping langdetect input
(2000 chars) and skipping lang/perplexity work for docs already failing the
length gate — verdicts unchanged on the seeded corpus (1840/2000 kept both
runs). Small-sample timings (±10% run-to-run on this shared sandbox) are
reported, not dressed up as guarantees.
