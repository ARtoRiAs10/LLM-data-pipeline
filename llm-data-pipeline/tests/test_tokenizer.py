import os
import uuid

from spark_pipeline.tokenizer_utils import train_tokenizer, encode_documents

CORPUS = [
    "The quick brown fox jumps over the lazy dog near the river bank.",
    "A second document about distributed systems and consensus protocols.",
    "Sourdough bread relies on wild yeast to leaven the dough slowly.",
] * 5  # repeat so the BPE trainer has enough signal for a tiny vocab


def test_train_tokenizer_and_encode_documents(tmp_path):
    tok_path = os.path.join(tmp_path, "tok.json")
    tokenizer = train_tokenizer(CORPUS, vocab_size=300, save_path=tok_path)
    assert os.path.exists(tok_path)
    assert tokenizer.get_vocab_size() > 0

    docs = [{"doc_id": str(uuid.uuid4()), "source_id": "web_crawl", "text": t}
            for t in CORPUS[:2]]
    encoded = encode_documents(tokenizer, docs)

    assert len(encoded) == 2
    for d in encoded:
        assert "token_ids" in d and isinstance(d["token_ids"], list)
        assert len(d["token_ids"]) == d["n_tokens"]
        # bos/eos wrapping
        assert d["token_ids"][0] == tokenizer.token_to_id("<bos>")
        assert d["token_ids"][-1] == tokenizer.token_to_id("<eos>")
