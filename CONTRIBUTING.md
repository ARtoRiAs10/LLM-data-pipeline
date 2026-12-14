# Contributing

## Setup (Python 3.11–3.12)

```bash
cd llm-data-pipeline
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt          # core + test/lint/security tools
pip install -r requirements-ml.txt           # only for training/ work (torch)
pip install -r requirements-ops.txt          # only for Spark/Airflow/Streamlit work
pre-commit install                            # ruff + gitleaks hooks
```

## Before you push

```bash
cd llm-data-pipeline
ruff check . && ruff format --check .
python -m pytest -q                           # full suite (torch tests skip w/o torch)
python -m pytest --cov -q                     # coverage gate: 78% (needs torch installed)
python benchmarks/bench.py --n 2000 --repeat 3
```

CI runs exactly these gates (see `.github/workflows/ci.yml`): lint/format,
tests on 3.11+3.12, a torch job enforcing the coverage gate, pip-audit +
bandit, and a Docker build.

## Conventions

- Conventional commits (`feat:`, `fix:`, `test:`, `docs:`, `chore:`), small and single-purpose.
- New pipeline stages need: unit test + one BDD scenario in `tests/*.feature` where behavior is user-visible.
- Raw documents are untrusted input: validate at the boundary (`spark_pipeline/schema.py`), never swallow malformed records silently — quarantine with a reason and count it.
- Deterministic tests only: seed RNGs, no network, no wall-clock dependence. Unseeded `random`/`DetectorFactory` usage in production code paths is a review blocker.
- Never commit secrets, `.env` files, data, shards, checkpoints, or `SKILL.md`.
