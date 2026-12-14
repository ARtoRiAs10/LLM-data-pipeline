# ADR-0001: Keep layout, split requirements

- **Status:** accepted (1.4.0 production upgrade)
- **Context:** App code lives nested in `llm-data-pipeline/` while git/CI live at
  the root; one `requirements.txt` forced Airflow+PySpark+torch+Streamlit together
  (unresolvable on newer Pythons, heavy for unit tests).
- **Decision:** Keep the nested layout (smallest safe change; README history and
  paths in docs/DAG already reference it). Split dependencies into
  core (`requirements.txt`) / ml / ops / dev, pin Python 3.11–3.12, and put CI at
  the repo root with `working-directory: llm-data-pipeline`.
- **Consequences:** `pip install -r requirements.txt` no longer installs torch or
  Airflow (breaking, documented in CHANGELOG). Unit tests run in seconds without
  the heavy ops stack; the DAG structure is additionally guarded by an AST test
  that needs no Airflow install.
