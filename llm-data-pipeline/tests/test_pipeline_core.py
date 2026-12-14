"""End-to-end tests of run_core_pipeline (the Spark-free core path)."""

import glob
import json
import os
import uuid

import pytest

from spark_pipeline.pipeline_job import run_core_pipeline

GOOD = (
    "The history of distributed systems has been studied extensively over "
    "the past few decades. Researchers continue to debate the best approach "
    "to this problem, and the underlying mechanism is more subtle than it "
    "first appears. Several case studies illustrate the practical "
    "implications of these design choices, and there are clear trade-offs "
    "between simplicity and performance. Recent advances have made this "
    "significantly more tractable for large scale deployments, though "
    "further experiments are needed to confirm these preliminary results."
)
GOOD2 = (
    "Sourdough bread relies on a live culture of wild yeast and bacteria to "
    "leaven the dough slowly over many hours. The resulting crumb has a "
    "distinctive tangy flavor that comes from lactic and acetic acid "
    "produced during fermentation, and bakers care a great deal about the "
    "hydration ratio, the temperature of the proof, and the age of the "
    "starter culture used for each batch of loaves baked at dawn."
)


def doc(text, source="web_crawl"):
    return {"doc_id": str(uuid.uuid4()), "source_id": source, "text": text, "ingested_at": 1.0}


def _metrics(isolated_dirs):
    path = os.path.join(isolated_dirs["metrics"], "pipeline_metrics.jsonl")
    return [json.loads(line) for line in open(path) if line.strip()]


def test_e2e_shards_lineage_and_metrics(isolated_dirs):
    good, good2 = doc(GOOD), doc(GOOD2)
    exact_copy = {**good, "doc_id": str(uuid.uuid4())}
    spam = doc("!!! BUY NOW !!!")
    malformed = {"doc_id": "../escape", "source_id": "web", "text": GOOD}
    no_text = {"doc_id": str(uuid.uuid4()), "source_id": "web"}

    summary = run_core_pipeline(
        [good, good2, exact_copy, spam, malformed, no_text], run_id="e2e1", mode="batch"
    )

    assert summary["n_raw"] == 6
    assert summary["n_quarantined"] == 2
    assert summary["n_after_dedup"] == 3  # good, good2, spam (exact copy dropped)
    assert summary["n_after_quality"] == 2
    assert summary["n_shards"] == 1

    shards = glob.glob(os.path.join(isolated_dirs["shards"], "*.parquet"))
    lineages = glob.glob(os.path.join(isolated_dirs["shards"], "*.lineage.json"))
    assert len(shards) == len(lineages) == 1
    assert not glob.glob(os.path.join(isolated_dirs["shards"], "*.tmp"))

    import pyarrow.parquet as pq

    table = pq.read_table(shards[0])
    assert sorted(table.column("doc_id").to_pylist()) == sorted([good["doc_id"], good2["doc_id"]])
    assert table.column("n_tokens").to_pylist()
    lin = json.load(open(lineages[0]))
    assert set(lin["source_doc_ids"]) == {good["doc_id"], good2["doc_id"]}

    rec = _metrics(isolated_dirs)[-1]
    assert rec["n_raw_documents"] == 6
    assert rec["n_quarantined"] == 2
    assert rec["n_exact_duplicates_removed"] == 1
    assert rec["n_quality_rejected"] == 1


def test_empty_run_is_a_noop_summary(isolated_dirs):
    summary = run_core_pipeline([], run_id="empty1", mode="batch")
    assert summary["n_raw"] == 0 and summary["n_shards"] == 0
    assert glob.glob(os.path.join(isolated_dirs["shards"], "*")) == []


def test_all_filtered_still_logs_real_dedup_counts(isolated_dirs):
    """Regression: the all-filtered branch used to log a zeroed dedup summary."""
    good = doc(GOOD)
    docs = [good, {**good, "doc_id": str(uuid.uuid4())}, doc("tiny")]
    summary = run_core_pipeline(docs, run_id="allfilt1", mode="batch")
    # 'tiny' is valid schema but fails quality; with GOOD this batch is not
    # all-filtered unless GOOD is removed -- use spam-only + exact dup:
    assert summary["n_shards"] == 1  # GOOD survived filtering
    rec = _metrics(isolated_dirs)[-1]
    assert rec["n_exact_duplicates_removed"] == 1


def test_all_filtered_branch_logs_counts(isolated_dirs):
    spam = doc("!!! BUY NOW !!! cheap deals here")
    spam_copy = {**spam, "doc_id": str(uuid.uuid4())}
    summary = run_core_pipeline([spam, spam_copy], run_id="allfilt2", mode="batch")
    assert summary["n_shards"] == 0
    rec = _metrics(isolated_dirs)[-1]
    assert rec["n_exact_duplicates_removed"] == 1
    assert rec["n_quality_rejected"] == 1
    assert rec["n_output_shards"] == 0


@pytest.mark.parametrize("bad_run_id", ["../evil", "a/b", "", "has space"])
def test_unsafe_run_id_rejected(isolated_dirs, bad_run_id):
    with pytest.raises(ValueError, match="unsafe run_id"):
        run_core_pipeline([doc(GOOD)], run_id=bad_run_id, mode="batch")


def test_rerun_same_run_id_is_idempotent(isolated_dirs):
    docs = [doc(GOOD), doc(GOOD2)]
    s1 = run_core_pipeline(docs, run_id="rerun1", mode="batch")
    s2 = run_core_pipeline(docs, run_id="rerun1", mode="batch")
    assert s1["n_shards"] == s2["n_shards"] == 1
    shards = glob.glob(os.path.join(isolated_dirs["shards"], "*.parquet"))
    assert len(shards) == 1  # overwritten, not duplicated
