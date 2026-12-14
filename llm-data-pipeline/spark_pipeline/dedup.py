"""
Deduplication stage.

Two layers, mirroring how real pretraining pipelines (e.g. CCNet / RedPajama /
Dolma style dedup) operate:

  1. EXACT dedup - hash the normalized text, drop repeats. Cheap, catches
     verbatim re-crawls / mirrors.
  2. NEAR-duplicate dedup - MinHash signatures + LSH banding to find document
     pairs above a Jaccard-similarity threshold on word shingles, without the
     O(n^2) cost of comparing every pair directly.

The functions here are plain-Python / pandas friendly so they can be unit
tested in isolation, and are also what the Spark job calls per-partition
(see pipeline_job.py) via mapPartitions, which is the standard way to run
stateful dedup logic (building a local LSH index) efficiently in Spark
instead of using a naive UDF per row.
"""

import hashlib
import re
from dataclasses import dataclass

from datasketch import MinHash, MinHashLSH

from config import LSH_JACCARD_THRESHOLD, MINHASH_NUM_PERM, MINHASH_SHINGLE_SIZE


def normalize_text(text: str) -> str:
    """Lowercase + collapse whitespace + strip punctuation noise for hashing."""
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text.strip()


def exact_hash(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def word_shingles(text: str, k: int = MINHASH_SHINGLE_SIZE):
    words = normalize_text(text).split()
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def build_minhash(text: str, num_perm: int = MINHASH_NUM_PERM) -> MinHash:
    mh = MinHash(num_perm=num_perm)
    for shingle in word_shingles(text):
        mh.update(shingle.encode("utf-8"))
    return mh


@dataclass
class DedupResult:
    doc_id: str
    is_duplicate: bool
    dup_type: str | None  # "exact" | "near" | None
    duplicate_of: str | None  # doc_id of the retained document it duplicates


def dedup_exact(docs: list[dict]) -> tuple[list[dict], list[DedupResult]]:
    """First pass: exact-hash dedup. `docs` need 'doc_id' and 'text'."""
    seen: dict[str, str] = {}
    kept, results = [], []
    for d in docs:
        h = exact_hash(d["text"])
        if h in seen:
            results.append(DedupResult(d["doc_id"], True, "exact", seen[h]))
        else:
            seen[h] = d["doc_id"]
            kept.append(d)
            results.append(DedupResult(d["doc_id"], False, None, None))
    return kept, results


def dedup_near(
    docs: list[dict], threshold: float = LSH_JACCARD_THRESHOLD, num_perm: int = MINHASH_NUM_PERM
) -> tuple[list[dict], list[DedupResult]]:
    """
    Second pass: MinHash/LSH near-duplicate dedup over documents that survived
    exact dedup. Keeps the first-seen document in each near-dup cluster.
    """
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    minhashes: dict[str, MinHash] = {}
    kept, results = [], []

    for d in docs:
        if not word_shingles(d["text"]):
            # Empty-text docs have an empty MinHash signature; inserting one
            # into the LSH index would make every later empty doc a
            # 'near-duplicate' of it. Keep them here and let the quality
            # filter reject them with a proper reason.
            kept.append(d)
            results.append(DedupResult(d["doc_id"], False, None, None))
            continue
        mh = build_minhash(d["text"], num_perm=num_perm)
        candidates = lsh.query(mh)
        if candidates:
            # near-duplicate of an already-kept document
            original = candidates[0]
            results.append(DedupResult(d["doc_id"], True, "near", original))
        else:
            lsh.insert(d["doc_id"], mh)
            minhashes[d["doc_id"]] = mh
            kept.append(d)
            results.append(DedupResult(d["doc_id"], False, None, None))
    return kept, results


def dedup_documents(docs: list[dict]) -> tuple[list[dict], list[DedupResult]]:
    """Run exact dedup then near-dup dedup; returns surviving docs + a full
    audit trail (one DedupResult per input doc) used for lineage + metrics."""
    after_exact, exact_results = dedup_exact(docs)
    after_near, near_results = dedup_near(after_exact)

    # merge audit trails: exact_results already covers every input doc_id;
    # overwrite entries for docs that also went through the near-dup pass.
    near_by_id = {r.doc_id: r for r in near_results}
    merged = []
    for r in exact_results:
        if r.is_duplicate:
            merged.append(r)  # already dropped at exact stage
        else:
            merged.append(near_by_id[r.doc_id])
    return after_near, merged
