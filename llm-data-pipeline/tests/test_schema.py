import pytest

from spark_pipeline.schema import is_safe_id, validate_doc, validate_documents

GOOD = {"doc_id": "doc-1", "source_id": "web_crawl", "text": "hello world", "ingested_at": 123.0}


@pytest.mark.parametrize(
    "doc,reason",
    [
        ("not-a-dict", "not_an_object"),
        ({"source_id": "web", "text": "x"}, "invalid_doc_id"),
        ({**GOOD, "doc_id": "../escape"}, "invalid_doc_id"),
        ({**GOOD, "doc_id": "a/b"}, "invalid_doc_id"),
        ({**GOOD, "doc_id": ""}, "invalid_doc_id"),
        ({**GOOD, "doc_id": 42}, "invalid_doc_id"),
        ({**GOOD, "source_id": "bad source!"}, "invalid_source_id"),
        ({**GOOD, "text": 123}, "invalid_text_type"),
        ({**GOOD, "text": "x" * 200_001}, "text_too_large"),
        ({**GOOD, "ingested_at": "yesterday"}, "invalid_ingested_at"),
    ],
)
def test_validate_doc_reasons(doc, reason):
    assert reason in validate_doc(doc)


def test_validate_doc_accepts_minimal_good_doc():
    assert validate_doc(GOOD) == []
    assert validate_doc({"doc_id": "d1", "source_id": "web", "text": ""}) == []


def test_validate_documents_splits_valid_and_quarantined():
    valid, quarantined = validate_documents([GOOD, {"bad": True}, GOOD])
    assert valid == [GOOD, GOOD]
    assert len(quarantined) == 1
    assert "invalid_doc_id" in quarantined[0]["reasons"]


@pytest.mark.parametrize("value", ["a", "shard-run-00001", "train-abc123", "v1.4.0"])
def test_is_safe_id_accepts_normal_ids(value):
    assert is_safe_id(value)


@pytest.mark.parametrize("value", ["../x", "a/b", "a\\b", "..", "", "a b", None, 7, "x" * 200])
def test_is_safe_id_rejects_traversal_and_junk(value):
    assert not is_safe_id(value)
