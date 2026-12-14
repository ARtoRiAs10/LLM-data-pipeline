"""
Central, validated configuration for the LLM pretraining data pipeline.

Single typed entry point (``load_config``): every module imports the
module-level constants below for backwards compatibility, but they are all
derived from one validated ``Config`` instance. Invalid environment values
fail fast with a ``ValueError`` naming the variable instead of surfacing
later as a confusing crash deep inside Spark/Kafka. Importing this module
has **no filesystem side effects** -- call ``ensure_dirs()`` explicitly
(the pipeline job and producer do).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

__all__ = [
    "Config",
    "load_config",
    "ensure_dirs",
    "CONFIG",
    "KAFKA_BOOTSTRAP_SERVERS",
    "KAFKA_TOPIC",
    "ROOT_DIR",
    "RAW_DIR",
    "PROCESSED_DIR",
    "SHARDS_DIR",
    "METRICS_DIR",
    "TOKENIZER_DIR",
    "CHECKPOINT_DIR",
    "PIPELINE_VERSION",
    "MIN_DOC_CHARS",
    "MAX_DOC_CHARS",
    "MIN_ALPHA_RATIO",
    "MAX_SYMBOL_RATIO",
    "MIN_MEAN_WORD_LEN",
    "MAX_MEAN_WORD_LEN",
    "ALLOWED_LANGUAGES",
    "MAX_PSEUDO_PERPLEXITY",
    "MINHASH_NUM_PERM",
    "MINHASH_SHINGLE_SIZE",
    "LSH_JACCARD_THRESHOLD",
    "VOCAB_SIZE",
    "SEQ_LEN",
    "DOCS_PER_SHARD",
]


def _env_float(env: dict, name: str, default: float) -> float:
    raw = env.get(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc


def _env_int(env: dict, name: str, default: int) -> int:
    raw = env.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


@dataclass(frozen=True)
class Config:
    """Validated pipeline configuration (see ``load_config``)."""

    root_dir: str
    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_topic: str = "raw-documents"
    pipeline_version: str = "v1.4.0"
    min_doc_chars: int = 200
    max_doc_chars: int = 200_000
    min_alpha_ratio: float = 0.6
    max_symbol_ratio: float = 0.10
    min_mean_word_len: float = 2.5
    max_mean_word_len: float = 12.0
    allowed_languages: frozenset = field(default_factory=lambda: frozenset({"en"}))
    max_pseudo_perplexity: float = 500.0
    minhash_num_perm: int = 128
    minhash_shingle_size: int = 3
    lsh_jaccard_threshold: float = 0.65
    vocab_size: int = 8000
    seq_len: int = 512
    docs_per_shard: int = 500

    # ---- derived paths -------------------------------------------------
    @property
    def raw_dir(self) -> str:
        return os.path.join(self.root_dir, "data", "raw")

    @property
    def processed_dir(self) -> str:
        return os.path.join(self.root_dir, "data", "processed")

    @property
    def shards_dir(self) -> str:
        return os.path.join(self.root_dir, "data", "shards")

    @property
    def metrics_dir(self) -> str:
        return os.path.join(self.root_dir, "data", "metrics")

    @property
    def tokenizer_dir(self) -> str:
        return os.path.join(self.root_dir, "data", "tokenizer")

    @property
    def checkpoint_dir(self) -> str:
        return os.path.join(self.root_dir, "data", "checkpoints")

    def data_dirs(self) -> tuple[str, ...]:
        return (
            self.raw_dir,
            self.processed_dir,
            self.shards_dir,
            self.metrics_dir,
            self.tokenizer_dir,
            self.checkpoint_dir,
        )

    def validate(self) -> Config:
        errors: list[str] = []
        if not self.kafka_bootstrap_servers.strip():
            errors.append("KAFKA_BOOTSTRAP_SERVERS must not be empty")
        if not self.kafka_topic.strip():
            errors.append("KAFKA_TOPIC must not be empty")
        if self.min_doc_chars < 1:
            errors.append("MIN_DOC_CHARS must be >= 1")
        if self.max_doc_chars < self.min_doc_chars:
            errors.append("MAX_DOC_CHARS must be >= MIN_DOC_CHARS")
        if not 0.0 <= self.min_alpha_ratio <= 1.0:
            errors.append("MIN_ALPHA_RATIO must be in [0, 1]")
        if not 0.0 <= self.max_symbol_ratio <= 1.0:
            errors.append("MAX_SYMBOL_RATIO must be in [0, 1]")
        if not 0 < self.min_mean_word_len <= self.max_mean_word_len:
            errors.append("mean word-length bounds must satisfy 0 < min <= max")
        if self.max_pseudo_perplexity <= 0:
            errors.append("MAX_PSEUDO_PERPLEXITY must be > 0")
        if self.minhash_num_perm < 1:
            errors.append("MINHASH_NUM_PERM must be >= 1")
        if self.minhash_shingle_size < 1:
            errors.append("MINHASH_SHINGLE_SIZE must be >= 1")
        if not 0.0 < self.lsh_jaccard_threshold <= 1.0:
            errors.append("LSH_JACCARD_THRESHOLD must be in (0, 1]")
        if self.vocab_size < 8:
            errors.append("VOCAB_SIZE must be >= 8")
        if self.seq_len < 2:
            errors.append("SEQ_LEN must be >= 2")
        if self.docs_per_shard < 1:
            errors.append("DOCS_PER_SHARD must be >= 1")
        if not self.allowed_languages:
            errors.append("ALLOWED_LANGUAGES must not be empty")
        if errors:
            raise ValueError("Invalid pipeline configuration: " + "; ".join(errors))
        return self


def load_config(env: dict | None = None) -> Config:
    """Build a validated Config from ``env`` (defaults to ``os.environ``)."""
    env = os.environ if env is None else env

    def _get(name, default):
        v = env.get(name)
        return default if v is None or v == "" else v

    root = _get("PIPELINE_ROOT", os.path.dirname(os.path.abspath(__file__)))
    if settings_root_set := env.get("PIPELINE_ROOT"):
        if not os.path.isdir(settings_root_set):
            raise ValueError(f"PIPELINE_ROOT={settings_root_set!r} is not an existing directory")
    langs = _get("ALLOWED_LANGUAGES", "en")
    cfg = Config(
        root_dir=root,
        kafka_bootstrap_servers=_get("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"),
        kafka_topic=_get("KAFKA_TOPIC", "raw-documents"),
        pipeline_version=_get("PIPELINE_VERSION", "v1.4.0"),
        min_doc_chars=_env_int(env, "MIN_DOC_CHARS", 200),
        max_doc_chars=_env_int(env, "MAX_DOC_CHARS", 200_000),
        min_alpha_ratio=_env_float(env, "MIN_ALPHA_RATIO", 0.6),
        max_symbol_ratio=_env_float(env, "MAX_SYMBOL_RATIO", 0.10),
        min_mean_word_len=_env_float(env, "MIN_MEAN_WORD_LEN", 2.5),
        max_mean_word_len=_env_float(env, "MAX_MEAN_WORD_LEN", 12.0),
        allowed_languages=frozenset(x.strip() for x in str(langs).split(",") if x.strip()),
        max_pseudo_perplexity=_env_float(env, "MAX_PSEUDO_PERPLEXITY", 500.0),
        minhash_num_perm=_env_int(env, "MINHASH_NUM_PERM", 128),
        minhash_shingle_size=_env_int(env, "MINHASH_SHINGLE_SIZE", 3),
        lsh_jaccard_threshold=_env_float(env, "LSH_JACCARD_THRESHOLD", 0.65),
        vocab_size=_env_int(env, "VOCAB_SIZE", 8000),
        seq_len=_env_int(env, "SEQ_LEN", 512),
        docs_per_shard=_env_int(env, "DOCS_PER_SHARD", 500),
    )
    return cfg.validate()


def ensure_dirs(cfg: Config | None = None) -> tuple[str, ...]:
    """Create the runtime data directories. Explicit -- never on import."""
    cfg = cfg or CONFIG
    for d in cfg.data_dirs():
        os.makedirs(d, exist_ok=True)
    return cfg.data_dirs()


CONFIG = load_config()

# ---- Backwards-compatible module constants (derived from CONFIG) -------
KAFKA_BOOTSTRAP_SERVERS = CONFIG.kafka_bootstrap_servers
KAFKA_TOPIC = CONFIG.kafka_topic
ROOT_DIR = CONFIG.root_dir
RAW_DIR = CONFIG.raw_dir
PROCESSED_DIR = CONFIG.processed_dir
SHARDS_DIR = CONFIG.shards_dir
METRICS_DIR = CONFIG.metrics_dir
TOKENIZER_DIR = CONFIG.tokenizer_dir
CHECKPOINT_DIR = CONFIG.checkpoint_dir
PIPELINE_VERSION = CONFIG.pipeline_version
MIN_DOC_CHARS = CONFIG.min_doc_chars
MAX_DOC_CHARS = CONFIG.max_doc_chars
MIN_ALPHA_RATIO = CONFIG.min_alpha_ratio
MAX_SYMBOL_RATIO = CONFIG.max_symbol_ratio
MIN_MEAN_WORD_LEN = CONFIG.min_mean_word_len
MAX_MEAN_WORD_LEN = CONFIG.max_mean_word_len
ALLOWED_LANGUAGES = set(CONFIG.allowed_languages)
MAX_PSEUDO_PERPLEXITY = CONFIG.max_pseudo_perplexity
MINHASH_NUM_PERM = CONFIG.minhash_num_perm
MINHASH_SHINGLE_SIZE = CONFIG.minhash_shingle_size
LSH_JACCARD_THRESHOLD = CONFIG.lsh_jaccard_threshold
VOCAB_SIZE = CONFIG.vocab_size
SEQ_LEN = CONFIG.seq_len
DOCS_PER_SHARD = CONFIG.docs_per_shard
