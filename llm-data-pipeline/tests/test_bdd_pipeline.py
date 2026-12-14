"""BDD step definitions for tests/features/pipeline.feature (pytest-bdd)."""

import glob
import json
import os
import uuid

import pytest
from pytest_bdd import given, scenario, then, when

from spark_pipeline.dedup import dedup_exact
from spark_pipeline.quality_filter import assess_quality

FLUENT = (
    "The history of distributed systems has been studied extensively over "
    "the past few decades. Researchers continue to debate the best approach "
    "to this problem, and the underlying mechanism is more subtle than it "
    "first appears. Several case studies illustrate the practical "
    "implications of these design choices, and there are clear trade-offs "
    "between simplicity and performance. Recent advances have made this "
    "significantly more tractable for large scale deployments, though "
    "further experiments are needed to confirm these preliminary results."
)
SPAM = "!!! CLICK HERE !!! BUY NOW $$$ !!!! amazing deal amazing deal !!!"


def _doc(text):
    return {"doc_id": str(uuid.uuid4()), "source_id": "web_crawl", "text": text}


@pytest.fixture
def ctx():
    """Shared step state (one dict per scenario)."""
    return {}


@scenario("pipeline.feature", "Exact duplicates are removed, distinct documents kept")
def test_bdd_exact_dedup():
    pass


@scenario("pipeline.feature", "Fluent text passes quality filtering, spam does not")
def test_bdd_quality():
    pass


@scenario("pipeline.feature", "Malformed raw records are quarantined, not dropped silently")
def test_bdd_quarantine(isolated_dirs):
    pass


@scenario("pipeline.feature", "End to end run writes shards with lineage sidecars")
def test_bdd_e2e(isolated_dirs):
    pass


@given('a document "the transformer relies on self-attention mechanisms"')
def _given_doc(ctx):
    ctx["original"] = _doc("the transformer relies on self-attention mechanisms")


@given("an exact copy of that document with a new id")
def _given_copy(ctx):
    ctx["copy"] = {**ctx["original"], "doc_id": str(uuid.uuid4())}
    return ctx


@given("a distinct document about sourdough bread fermentation")
def _given_distinct(ctx):
    ctx["distinct"] = _doc("sourdough bread fermentation wild yeast leaven dough")


@given("a fluent English paragraph about distributed systems")
def _given_fluent(ctx):
    ctx["fluent"] = _doc(FLUENT)


@given("a short symbol-heavy spam document")
def _given_spam(ctx):
    ctx["spam"] = _doc(SPAM)


@given("a batch with one valid document and one record missing its text")
def _given_batch(ctx):
    ctx["batch"] = [_doc(FLUENT), {"doc_id": str(uuid.uuid4()), "source_id": "web_crawl"}]


@given("raw documents written under an isolated pipeline root")
def _given_raw(ctx, isolated_dirs):
    ctx["dirs"] = isolated_dirs
    ctx["batch"] = [_doc(FLUENT), _doc(FLUENT + " Extra closing sentence here now.")]


@when("exact deduplication runs")
def _when_dedup(ctx):
    ctx["kept"], ctx["audit"] = dedup_exact([ctx["original"], ctx["copy"], ctx["distinct"]])


@when("quality assessment runs on both documents")
def _when_quality(ctx):
    ctx["fluent_verdict"] = assess_quality(ctx["fluent"])
    ctx["spam_verdict"] = assess_quality(ctx["spam"])


@when("the core pipeline runs on the batch")
def _when_pipeline(ctx, isolated_dirs):
    from spark_pipeline.pipeline_job import run_core_pipeline

    ctx["summary"] = run_core_pipeline(ctx["batch"], run_id="bdd-q", mode="batch")
    ctx["dirs"] = isolated_dirs


@when('the core pipeline runs with run id "bdd-e2e"')
def _when_e2e(ctx, isolated_dirs):
    from spark_pipeline.pipeline_job import run_core_pipeline

    ctx["summary"] = run_core_pipeline(ctx["batch"], run_id="bdd-e2e", mode="batch")
    ctx["dirs"] = isolated_dirs


@then("2 documents remain")
def _then_two(ctx):
    assert len(ctx["kept"]) == 2


@then("the copy is reported as an exact duplicate")
def _then_copy(ctx):
    result = next(r for r in ctx["audit"] if r.doc_id == ctx["copy"]["doc_id"])
    assert result.is_duplicate and result.dup_type == "exact"


@then("the fluent document passes")
def _then_fluent(ctx):
    assert ctx["fluent_verdict"].passed


@then("the spam document is rejected for length or symbol ratio")
def _then_spam(ctx):
    assert not ctx["spam_verdict"].passed
    assert (
        "too_short" in ctx["spam_verdict"].reasons
        or "high_symbol_ratio" in ctx["spam_verdict"].reasons
    )


@then("the valid document is processed")
def _then_valid(ctx):
    assert ctx["summary"]["n_after_quality"] >= 1


@then("the malformed record is counted as quarantined in the run metrics")
def _then_quarantined(ctx):
    assert ctx["summary"]["n_quarantined"] == 1
    path = os.path.join(ctx["dirs"]["metrics"], "pipeline_metrics.jsonl")
    rows = [json.loads(line) for line in open(path)]
    assert rows[-1]["n_quarantined"] == 1


@then("at least one parquet shard exists")
def _then_shards(ctx):
    ctx["shards"] = glob.glob(os.path.join(ctx["dirs"]["shards"], "*.parquet"))
    assert ctx["shards"]


@then("every shard has a matching lineage sidecar")
def _then_lineage(ctx):
    for shard in ctx["shards"]:
        stem = os.path.basename(shard)[: -len(".parquet")]
        sidecar = os.path.join(ctx["dirs"]["shards"], f"{stem}.lineage.json")
        assert os.path.exists(sidecar), sidecar


@then("a pipeline metrics record was logged")
def _then_metrics(ctx):
    path = os.path.join(ctx["dirs"]["metrics"], "pipeline_metrics.jsonl")
    assert os.path.exists(path)
    assert [json.loads(line) for line in open(path)][-1]["run_id"] == "bdd-e2e"
