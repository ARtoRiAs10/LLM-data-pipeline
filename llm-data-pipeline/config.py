"""
Central configuration for the LLM pretraining data pipeline.
Every module (Kafka producer, Spark job, Airflow DAG, training script,
dashboard) imports from here so paths / thresholds stay consistent.
"""
import os

# ---- Kafka ----
KAFKA_BOOTSTRAP_SERVERS = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
KAFKA_TOPIC = os.environ.get("KAFKA_TOPIC", "raw-documents")

# ---- Filesystem layout (all relative to project root, override via env for prod) ----
ROOT_DIR = os.environ.get("PIPELINE_ROOT", os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT_DIR, "data", "raw")            # batch-mode landing zone / kafka consumer sink
PROCESSED_DIR = os.path.join(ROOT_DIR, "data", "processed")  # intermediate (post dedup+filter)
SHARDS_DIR = os.path.join(ROOT_DIR, "data", "shards")       # final tokenized parquet shards
METRICS_DIR = os.path.join(ROOT_DIR, "data", "metrics")     # pipeline + training logs the dashboard reads
TOKENIZER_DIR = os.path.join(ROOT_DIR, "data", "tokenizer")
CHECKPOINT_DIR = os.path.join(ROOT_DIR, "data", "checkpoints")

for d in (RAW_DIR, PROCESSED_DIR, SHARDS_DIR, METRICS_DIR, TOKENIZER_DIR, CHECKPOINT_DIR):
    os.makedirs(d, exist_ok=True)

# ---- Pipeline versioning (written into shard lineage metadata) ----
PIPELINE_VERSION = "v1.3.0"

# ---- Quality filter thresholds ----
MIN_DOC_CHARS = 200
MAX_DOC_CHARS = 200_000
MIN_ALPHA_RATIO = 0.6          # fraction of alphabetic chars among non-space chars
MAX_SYMBOL_RATIO = 0.10        # fraction of "junk" symbol chars
MIN_MEAN_WORD_LEN = 2.5
MAX_MEAN_WORD_LEN = 12.0
ALLOWED_LANGUAGES = {"en"}
MAX_PSEUDO_PERPLEXITY = 500.0   # unigram-frequency based proxy, see quality_filter.py

# ---- Near-duplicate detection (MinHash / LSH) ----
MINHASH_NUM_PERM = 128
MINHASH_SHINGLE_SIZE = 3        # word-shingle size
LSH_JACCARD_THRESHOLD = 0.65    # docs above this estimated similarity are treated as near-dupes

# ---- Tokenization / sharding ----
VOCAB_SIZE = 8000
SEQ_LEN = 512                # training context length
DOCS_PER_SHARD = 500         # controls shard file size -> streaming-friendly chunks
