# Security policy

## Reporting

Report vulnerabilities privately via GitHub Security Advisories
("Report a vulnerability" on this repository). Do not open a public issue
for an unpatched vulnerability. Expect an acknowledgement within a few days;
this is a maintainer-run reference project, not a staffed product.

## Scope notes

- This pipeline processes **synthetic** text by default. If you point it at
  real crawled data, treat every raw record as untrusted (see
  `spark_pipeline/schema.py`) and apply the controls in
  `docs/owasp-checklist.md` — in particular PII handling before sharding.
- No authentication exists on the Streamlit dashboard or Airflow webserver;
  run them on trusted networks / localhost only (the compose file binds
  dashboard/Kafka/ZooKeeper ports to `127.0.0.1` for this reason).
- Secrets: none are required by design. Never commit `.env`; rotate anything
  that was ever committed (git history is forever).
- Dependencies: Dependabot opens weekly pip/docker/actions PRs; CI runs
  `pip-audit` and `bandit`. Known-old ops pins (Airflow 2.9.3, PySpark 3.5.1)
  are tracked in `docs/owasp-checklist.md`.
