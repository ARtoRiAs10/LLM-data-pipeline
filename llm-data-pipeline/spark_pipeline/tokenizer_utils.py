"""
BPE tokenizer used to turn filtered/deduped documents into token-id sequences
before sharding. Trained locally from the corpus itself (via HuggingFace
`tokenizers`) so the whole pipeline runs offline / air-gapped - no dependency
on downloading a pretrained tokenizer.
"""

import os

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from config import TOKENIZER_DIR, VOCAB_SIZE

TOKENIZER_PATH = os.path.join(TOKENIZER_DIR, "bpe_tokenizer.json")

SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]


def train_tokenizer(
    texts: list[str], vocab_size: int = VOCAB_SIZE, save_path: str = TOKENIZER_PATH
) -> Tokenizer:
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))  # noqa: S106 # nosec B106 - unk token, not a secret
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=SPECIAL_TOKENS)
    if not texts:
        raise ValueError("cannot train a tokenizer on an empty corpus")
    tokenizer.train_from_iterator(texts, trainer=trainer)
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    # Atomic save: a crash mid-write must not leave a truncated tokenizer
    # that later runs silently load.
    tmp_path = save_path + ".tmp"
    tokenizer.save(tmp_path)
    os.replace(tmp_path, save_path)
    return tokenizer


def load_or_train_tokenizer(
    texts: list[str] | None = None, path: str = TOKENIZER_PATH
) -> Tokenizer:
    if os.path.exists(path):
        return Tokenizer.from_file(path)
    if not texts:
        raise FileNotFoundError(f"No tokenizer found at {path} and no texts provided to train one.")
    return train_tokenizer(texts, save_path=path)


def encode_documents(tokenizer: Tokenizer, docs: list[dict]) -> list[dict]:
    """Adds a 'token_ids' field (list[int]) to each doc dict."""
    out = []
    bos_id = tokenizer.token_to_id("<bos>")
    eos_id = tokenizer.token_to_id("<eos>")
    if bos_id is None or eos_id is None:
        raise ValueError(
            "tokenizer is missing <bos>/<eos> special tokens; retrain it with train_tokenizer()"
        )
    for d in docs:
        ids = tokenizer.encode(d["text"]).ids
        d2 = dict(d)
        d2["token_ids"] = [bos_id] + ids + [eos_id]
        d2["n_tokens"] = len(d2["token_ids"])
        out.append(d2)
    return out
