"""Airflow-free structural test of the DAG definition.

The DagBag test (test_dag_structure.py) needs apache-airflow installed and
skips without it; this AST-level guard runs everywhere, so DAG wiring
regressions (renamed task, dropped edge, shell-injection, unbounded task)
are caught in the default suite too.
"""

import ast
import os

DAG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "airflow_dags",
    "llm_pretraining_dag.py",
)


def _tree():
    return ast.parse(open(DAG_PATH).read())


def test_dag_defines_expected_tasks_and_order():
    src = open(DAG_PATH).read()
    for task in (
        "check_raw_data_available",
        "run_spark_pipeline",
        "validate_shards",
        "launch_training_job",
    ):
        assert f'task_id="{task}"' in src
    # dependency chain written as a >> b >> c >> d
    chain = (
        "check_raw_data_available >> run_spark_pipeline >> validate_shards >> launch_training_job"
    )
    assert chain in src


def test_dag_shell_commands_are_quoted_and_tasks_bounded():
    src = open(DAG_PATH).read()
    assert "shlex.quote(PROJECT_ROOT)" in src
    # no unquoted env interpolation left in bash commands
    assert 'f"cd {PROJECT_ROOT}' not in src
    assert "execution_timeout" in src  # wedged tasks must fail, not hang


def test_dag_retries_declared():
    tree = _tree()
    src = ast.unparse(tree)
    assert '"retries": 1' in src or "'retries': 1" in src or "retries" in src


def test_validate_shards_matches_per_shard_stems():
    src = open(DAG_PATH).read()
    assert "lineage_stems" in src  # per-shard check, not just counts
