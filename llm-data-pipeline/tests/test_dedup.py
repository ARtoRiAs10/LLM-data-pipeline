import uuid

from spark_pipeline.dedup import dedup_documents, dedup_exact, dedup_near, exact_hash


def make_doc(text, source_id="web_crawl"):
    return {"doc_id": str(uuid.uuid4()), "source_id": source_id, "text": text}


ORIGINAL_TEXT = (
    "The transformer architecture relies on self-attention to weigh the "
    "relevance of different tokens in a sequence. This mechanism allows the "
    "model to capture long-range dependencies without recurrence. Since its "
    "introduction it has become the dominant approach across natural "
    "language processing tasks."
)

NEAR_DUPLICATE_TEXT = (
    "The transformer architecture relies on self-attention to weigh the "
    "relevance of tokens in a sequence. This mechanism allows the model to "
    "capture long-range dependencies without using recurrence at all. Since "
    "its introduction it has become the dominant approach across natural "
    "language processing tasks."
)

DISTINCT_TEXT = (
    "Sourdough bread relies on a live culture of wild yeast and bacteria to "
    "leaven the dough slowly over many hours. The resulting crumb has a "
    "distinctive tangy flavor that comes from lactic and acetic acid "
    "produced during fermentation."
)


def test_exact_dedup_removes_verbatim_repeat_but_keeps_distinct_docs():
    d1 = make_doc(ORIGINAL_TEXT)
    d2 = dict(d1)
    d2["doc_id"] = str(uuid.uuid4())  # identical text, different id -> exact dupe
    d3 = make_doc(DISTINCT_TEXT)

    kept, audit = dedup_exact([d1, d2, d3])

    kept_ids = {d["doc_id"] for d in kept}
    assert d1["doc_id"] in kept_ids
    assert d3["doc_id"] in kept_ids
    assert d2["doc_id"] not in kept_ids
    assert len(kept) == 2

    dupe_result = next(r for r in audit if r.doc_id == d2["doc_id"])
    assert dupe_result.is_duplicate is True
    assert dupe_result.dup_type == "exact"


def test_near_dedup_removes_known_near_duplicate_pair_without_removing_distinct_docs():
    original = make_doc(ORIGINAL_TEXT)
    near_dupe = make_doc(NEAR_DUPLICATE_TEXT)
    distinct = make_doc(DISTINCT_TEXT)

    kept, audit = dedup_near([original, near_dupe, distinct])

    kept_ids = {d["doc_id"] for d in kept}
    # the near-duplicate must be dropped, the original and the distinct doc must survive
    assert original["doc_id"] in kept_ids
    assert distinct["doc_id"] in kept_ids
    assert near_dupe["doc_id"] not in kept_ids
    assert len(kept) == 2

    dupe_result = next(r for r in audit if r.doc_id == near_dupe["doc_id"])
    assert dupe_result.is_duplicate is True
    assert dupe_result.dup_type == "near"
    assert dupe_result.duplicate_of == original["doc_id"]


def test_full_dedup_pipeline_handles_exact_and_near_together():
    original = make_doc(ORIGINAL_TEXT)
    exact_copy = dict(original)
    exact_copy["doc_id"] = str(uuid.uuid4())
    near_dupe = make_doc(NEAR_DUPLICATE_TEXT)
    distinct = make_doc(DISTINCT_TEXT)

    kept, audit = dedup_documents([original, exact_copy, near_dupe, distinct])

    kept_ids = {d["doc_id"] for d in kept}
    assert kept_ids == {original["doc_id"], distinct["doc_id"]}
    assert len(audit) == 4  # one audit entry per input doc

    reasons = {r.doc_id: r for r in audit}
    assert reasons[exact_copy["doc_id"]].dup_type == "exact"
    assert reasons[near_dupe["doc_id"]].dup_type == "near"
    assert reasons[original["doc_id"]].is_duplicate is False
    assert reasons[distinct["doc_id"]].is_duplicate is False


def test_exact_hash_is_normalization_robust():
    assert exact_hash("Hello,   World!") == exact_hash("hello world")
