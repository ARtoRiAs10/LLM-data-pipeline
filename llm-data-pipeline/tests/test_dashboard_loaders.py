import json

from dashboard.loaders import load_jsonl, load_lineage


def test_load_jsonl_missing_file(tmp_path):
    df, skipped = load_jsonl(str(tmp_path / "nope.jsonl"))
    assert df.empty and skipped == 0


def test_load_jsonl_skips_malformed_lines(tmp_path):
    p = tmp_path / "m.jsonl"
    p.write_text('{"a": 1}\nnot json\n\n{"a": 2}\n{"broken"\n')
    df, skipped = load_jsonl(str(p))
    assert df["a"].tolist() == [1, 2]
    assert skipped == 2


def test_load_lineage_skips_unreadable_sidecars(tmp_path):
    (tmp_path / "shard-1.lineage.json").write_text(json.dumps({"shard_id": "s1"}))
    (tmp_path / "shard-2.lineage.json").write_text("{nope")
    df, skipped = load_lineage(str(tmp_path))
    assert df["shard_id"].tolist() == ["s1"]
    assert skipped == 1


def test_load_lineage_empty_dir(tmp_path):
    df, skipped = load_lineage(str(tmp_path))
    assert df.empty and skipped == 0
