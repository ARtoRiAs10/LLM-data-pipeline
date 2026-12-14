"""Guard tests for dedup / quality / tokenizer edge cases."""

import pytest

from spark_pipeline.dedup import dedup_near, word_shingles
from spark_pipeline.quality_filter import assess_quality, filter_documents
from spark_pipeline.tokenizer_utils import encode_documents, train_tokenizer
from tests.test_quality_filter import GOOD_TEXT, LOW_QUALITY_TEXT


def make_doc(text, doc_id="d1"):
    return {"doc_id": doc_id, "source_id": "web_crawl", "text": text}


def test_filter_documents_positional_with_duplicate_doc_ids():
    """Regression: doc_id-set mapping kept/dropped wrong docs on id collision."""
    good = make_doc(GOOD_TEXT, doc_id="same-id")
    bad = make_doc(LOW_QUALITY_TEXT, doc_id="same-id")
    kept, verdicts = filter_documents([good, bad])
    assert kept == [good]
    assert len(verdicts) == 2


def test_assess_quality_rejects_malformed_doc_clearly():
    with pytest.raises(ValueError, match="string 'text'"):
        assess_quality({"doc_id": "x", "text": 5})
    with pytest.raises(ValueError, match="string 'text'"):
        assess_quality("not-a-dict")


def test_language_detection_is_deterministic():
    french = (
        "Ceci est un long paragraphe en francais qui parle de "
        "l'histoire des systemes distribues et des approches "
        "modernes de traitement du langage naturel. " * 3
    )
    v1 = assess_quality(make_doc(french))
    v2 = assess_quality(make_doc(french))
    assert v1.passed == v2.passed and v1.reasons == v2.reasons
    assert "disallowed_language" in v1.reasons


def test_short_doc_skips_expensive_checks_in_stats():
    v = assess_quality(make_doc("too short"))
    assert v.passed is False
    assert "pseudo_perplexity" not in v.stats  # not computed for short docs


def test_dedup_near_keeps_empty_text_docs_for_quality_filter():
    docs = [make_doc("", "e1"), make_doc("", "e2"), make_doc("some real text here ok", "r1")]
    kept, audit = dedup_near(docs)
    assert {d["doc_id"] for d in kept} == {"e1", "e2", "r1"}


def test_word_shingles_short_and_empty():
    assert word_shingles("") == set()
    assert word_shingles("one two") == {"one two"}
    assert len(word_shingles("a b c d", k=2)) == 3


def test_train_tokenizer_rejects_empty_corpus(tmp_path):
    with pytest.raises(ValueError, match="empty corpus"):
        train_tokenizer([], vocab_size=100, save_path=str(tmp_path / "t.json"))


def test_encode_documents_rejects_tokenizer_without_bos_eos():
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE(unk_token="<unk>"))  # noqa: S106
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.train_from_iterator(
        ["hello world this is a test corpus for bpe"], trainer=trainers.BpeTrainer(vocab_size=50)
    )
    with pytest.raises(ValueError, match="<bos>/<eos>"):
        encode_documents(tok, [make_doc("hello")])


def test_load_or_train_missing_without_texts_raises(tmp_path):
    from spark_pipeline.tokenizer_utils import load_or_train_tokenizer

    with pytest.raises(FileNotFoundError, match="no texts"):
        load_or_train_tokenizer(texts=None, path=str(tmp_path / "nope.json"))
