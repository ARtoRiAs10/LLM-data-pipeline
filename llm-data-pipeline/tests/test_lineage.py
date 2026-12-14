import json
import os

import pytest

from spark_pipeline.dedup import DedupResult
from spark_pipeline.lineage import build_shard_lineage, write_lineage
from spark_pipeline.quality_filter import QualityVerdict


def _docs():
    return [
        {"doc_id": "d1", "source_id": "web_crawl", "text": "a"},
        {"doc_id": "d2", "source_id": "wiki_dump", "text": "b"},
    ]


def test_build_shard_lineage_counts_sources_and_runs():
    dedup_audit = [
        DedupResult("d1", False, None, None),
        DedupResult("dX", True, "exact", "d1"),
        DedupResult("dY", True, "near", "d1"),
    ]
    quality_audit = [
        QualityVerdict("d1", True),
        QualityVerdict("dZ", False, ["too_short", "high_perplexity"]),
    ]
    lin = build_shard_lineage("shard-r-00000", "r", _docs(), dedup_audit, quality_audit)
    assert lin["source_id_counts"] == {"web_crawl": 1, "wiki_dump": 1}
    assert lin["source_doc_ids"] == ["d1", "d2"]
    assert lin["dedup_summary"] == {"exact_duplicates_removed": 1, "near_duplicates_removed": 1}
    # run-level keys are explicit (legacy keys hold run totals -- documented)
    assert lin["run_dedup_summary"] == lin["dedup_summary"]
    assert lin["run_quality_summary"]["reject_reason_counts"] == {
        "too_short": 1,
        "high_perplexity": 1,
    }
    assert lin["pipeline_version"]


def test_write_lineage_roundtrips_and_leaves_no_tmp(tmp_path):
    lin = build_shard_lineage("shard-r-00000", "r", _docs(), [], [])
    path = write_lineage(lin, str(tmp_path))
    assert json.load(open(path))["shard_id"] == "shard-r-00000"
    assert not os.path.exists(path + ".tmp")


@pytest.mark.parametrize("bad_id", ["../evil", "a/b", "..", ""])
def test_write_lineage_rejects_unsafe_shard_id(tmp_path, bad_id):
    lin = build_shard_lineage("ok-1", "r", _docs(), [], [])
    lin["shard_id"] = bad_id
    with pytest.raises(ValueError, match="unsafe shard_id"):
        write_lineage(lin, str(tmp_path))
    assert list(tmp_path.iterdir()) == []
