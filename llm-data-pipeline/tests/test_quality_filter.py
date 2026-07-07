import uuid

from spark_pipeline.quality_filter import assess_quality, filter_documents, pseudo_perplexity


def make_doc(text):
    return {"doc_id": str(uuid.uuid4()), "source_id": "web_crawl", "text": text}


GOOD_TEXT = (
    "The history of distributed systems has been studied extensively over "
    "the past few decades. Researchers continue to debate the best approach "
    "to this problem, and the underlying mechanism is more subtle than it "
    "first appears. Several case studies illustrate the practical "
    "implications of these design choices, and there are clear trade-offs "
    "between simplicity and performance. Recent advances have made this "
    "significantly more tractable for large scale deployments, though "
    "further experiments are needed to confirm these preliminary results."
)

# crafted low-quality example: short, symbol-heavy, keyword-stuffed spam
LOW_QUALITY_TEXT = "!!! CLICK HERE !!! BUY NOW $$$ !!!! amazing deal amazing deal !!!"

# crafted low-quality example: random character noise (should fail perplexity/alpha checks)
GIBBERISH_TEXT = "asdkj alskdj alskdjal skdjalskdj aslkdj alskdj qpwoeiru zxcvbnm " * 5


def test_quality_filter_accepts_fluent_document():
    verdict = assess_quality(make_doc(GOOD_TEXT))
    assert verdict.passed is True
    assert verdict.reasons == []


def test_quality_filter_rejects_crafted_low_quality_spam_example():
    verdict = assess_quality(make_doc(LOW_QUALITY_TEXT))
    assert verdict.passed is False
    # should be caught by at least length and/or symbol-ratio checks
    assert "too_short" in verdict.reasons or "high_symbol_ratio" in verdict.reasons


def test_quality_filter_rejects_gibberish_via_perplexity_or_alpha_checks():
    verdict = assess_quality(make_doc(GIBBERISH_TEXT))
    assert verdict.passed is False
    assert any(r in verdict.reasons for r in ("high_perplexity", "disallowed_language",
                                               "low_alpha_ratio"))


def test_pseudo_perplexity_is_lower_for_fluent_text_than_gibberish():
    assert pseudo_perplexity(GOOD_TEXT) < pseudo_perplexity(GIBBERISH_TEXT)


def test_filter_documents_keeps_good_and_drops_bad():
    good = make_doc(GOOD_TEXT)
    bad = make_doc(LOW_QUALITY_TEXT)
    kept, verdicts = filter_documents([good, bad])

    kept_ids = {d["doc_id"] for d in kept}
    assert good["doc_id"] in kept_ids
    assert bad["doc_id"] not in kept_ids
    assert len(verdicts) == 2
