"""
BPE tokenizer used to turn filtered/deduped documents into token-id sequences
before sharding. Trained locally from the corpus itself (via HuggingFace
`tokenizers`) so the whole pipeline runs offline / air-gapped - no dependency
on downloading a pretrained tokenizer.
"""
import os

from tokenizers import Tokenizer, trainers, models, pre_tokenizers, decoders

from config import TOKENIZER_DIR, VOCAB_SIZE

TOKENIZER_PATH = os.path.join(TOKENIZER_DIR, "bpe_tokenizer.json")

SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]


def train_tokenizer(texts: list[str], vocab_size: int = VOCAB_SIZE,
                     save_path: str = TOKENIZER_PATH) -> Tokenizer:
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=SPECIAL_TOKENS)
    tokenizer.train_from_iterator(texts, trainer=trainer)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    tokenizer.save(save_path)
    return tokenizer


def load_or_train_tokenizer(texts: list[str] | None = None,
                             path: str = TOKENIZER_PATH) -> Tokenizer:
    if os.path.exists(path):
        return Tokenizer.from_file(path)
    if not texts:
        raise FileNotFoundError(
            f"No tokenizer found at {path} and no texts provided to train one."
        )
    return train_tokenizer(texts, save_path=path)


def encode_documents(tokenizer: Tokenizer, docs: list[dict]) -> list[dict]:
    """Adds a 'token_ids' field (list[int]) to each doc dict."""
    out = []
    bos_id = tokenizer.token_to_id("<bos>")
    eos_id = tokenizer.token_to_id("<eos>")
    for d in docs:
        ids = tokenizer.encode(d["text"]).ids
        d2 = dict(d)
        d2["token_ids"] = [bos_id] + ids + [eos_id]
        d2["n_tokens"] = len(d2["token_ids"])
        out.append(d2)
    return out
