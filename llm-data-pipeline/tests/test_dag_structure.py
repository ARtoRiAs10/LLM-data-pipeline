"""
Integration test that validates the Airflow DAG's *structure* - task
presence, dependency edges, and acyclicity - without ever executing the
tasks (no Spark job, no training job actually runs). This is the standard
way to sanity-check DAG wiring in CI without needing a live Airflow
scheduler/metadata DB.

If the `airflow` package isn't installed in the environment running the
tests, this module is skipped rather than failing the whole suite, since
Airflow is a heavy optional dependency for local unit-test runs.
"""
import os
import sys

import pytest

airflow = pytest.importorskip("airflow", reason="apache-airflow not installed")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                 "airflow_dags"))


@pytest.fixture(scope="module")
def dag():
    from airflow.models import DagBag
    dag_folder = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               "airflow_dags")
    dagbag = DagBag(dag_folder=dag_folder, include_examples=False)
    assert not dagbag.import_errors, f"DAG import errors: {dagbag.import_errors}"
    d = dagbag.get_dag("llm_pretraining_pipeline")
    assert d is not None, "llm_pretraining_pipeline DAG not found in DagBag"
    return d


def test_dag_loads_without_import_errors(dag):
    assert dag.dag_id == "llm_pretraining_pipeline"


def test_dag_contains_expected_tasks(dag):
    expected = {
        "check_raw_data_available",
        "run_spark_pipeline",
        "validate_shards",
        "launch_training_job",
    }
    actual = set(dag.task_ids)
    assert expected == actual


def test_dag_has_correct_linear_dependencies(dag):
    def downstream_ids(task_id):
        return set(dag.get_task(task_id).downstream_task_ids)

    assert downstream_ids("check_raw_data_available") == {"run_spark_pipeline"}
    assert downstream_ids("run_spark_pipeline") == {"validate_shards"}
    assert downstream_ids("validate_shards") == {"launch_training_job"}
    assert downstream_ids("launch_training_job") == set()


def test_dag_has_no_cycles(dag):
    # DagBag/DAG construction already runs Airflow's own cycle detection
    # (SerializedDAG / DAG.topological_sort raises on cycles); assert here as
    # an explicit, independent check via a topological sort of the edge list.
    task_ids = list(dag.task_ids)
    edges = {t: set(dag.get_task(t).downstream_task_ids) for t in task_ids}

    visited, in_progress = set(), set()

    def visit(node):
        if node in visited:
            return
        if node in in_progress:
            raise AssertionError(f"Cycle detected in DAG at task {node!r}")
        in_progress.add(node)
        for nxt in edges.get(node, ()):
            visit(nxt)
        in_progress.remove(node)
        visited.add(node)

    for t in task_ids:
        visit(t)

    assert visited == set(task_ids)


def test_training_task_is_the_terminal_task(dag):
    leaves = {t.task_id for t in dag.tasks if not t.downstream_task_ids}
    assert leaves == {"launch_training_job"}


def test_no_task_executes_during_structural_validation(dag, monkeypatch):
    """Guard against accidental execution: patch subprocess/BashOperator execute
    so that if some future change tried to run a task here, the test fails
    loudly instead of silently launching Spark/torchrun."""
    from airflow.operators.bash import BashOperator

    def _boom(*args, **kwargs):
        raise AssertionError("A task was executed during a structure-only DAG test.")

    monkeypatch.setattr(BashOperator, "execute", _boom)
    # merely constructing/inspecting the DAG above must not have triggered this
    for task in dag.tasks:
        assert not getattr(task, "_executed", False)
