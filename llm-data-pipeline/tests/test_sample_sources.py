import random

from kafka_stream.sample_sources import SOURCES, make_document, make_near_duplicate


def test_document_shape():
    d = make_document()
    assert set(d) == {"doc_id", "source_id", "text", "ingested_at"}
    assert d["source_id"] in SOURCES
    assert isinstance(d["text"], str) and d["text"]
    assert isinstance(d["ingested_at"], float)


def test_forced_low_quality_and_duplicate_of():
    low = make_document(force_low_quality=True)
    assert any(sym in low["text"] for sym in ("!!!", "asdkj", "######", "a a a"))
    dup = make_document(force_duplicate_of="exact text here")
    assert dup["text"] == "exact text here"


def test_seeded_rng_is_reproducible():
    a, b = random.Random(7), random.Random(7)  # noqa: S311 - synthetic corpus
    seq_a = [make_document(rng=a)["text"] for _ in range(5)]
    seq_b = [make_document(rng=b)["text"] for _ in range(5)]
    assert seq_a == seq_b


def test_near_duplicate_is_a_minor_edit():
    orig = make_document(force_duplicate_of=" ".join(f"w{i}" for i in range(30)))
    near = make_near_duplicate(orig)
    assert near["doc_id"] != orig["doc_id"]
    assert "w10" in near["text"] and "w29" in near["text"]
    assert len(near["text"].split()) < len(orig["text"].split()) + 1
