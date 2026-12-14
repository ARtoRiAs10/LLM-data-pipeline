"""
Synthetic "raw text document" generator standing in for multiple upstream
crawl / ingestion sources (web crawl, wiki dump, forum export, books corpus...).
Each generated record carries a source_id so downstream lineage tracking can
tell which system a document came from.
"""

import random
import time
import uuid

SOURCES = ["web_crawl", "wiki_dump", "forum_export", "books_corpus", "news_feed"]

_TOPICS = [
    "the history of distributed systems",
    "how transformers process sequences",
    "climate patterns in the pacific northwest",
    "a recipe for sourdough bread",
    "the economics of semiconductor manufacturing",
    "notes on renaissance painting",
    "an introduction to graph theory",
    "the migration patterns of arctic terns",
    "principles of database indexing",
    "a short story about a lighthouse keeper",
    "the biomechanics of long-distance running",
    "the fermentation process in winemaking",
    "orbital mechanics for small satellites",
    "the origins of jazz improvisation",
    "urban planning in mid-sized cities",
    "the physiology of hibernation in mammals",
    "supply chain logistics for perishable goods",
    "typography and readable interface design",
    "the geology of volcanic island formation",
    "early cryptographic protocols",
]

_SENTENCES = [
    "This has been studied extensively over the past few decades.",
    "Researchers continue to debate the best approach to this problem.",
    "The underlying mechanism is more subtle than it first appears.",
    "Several case studies illustrate the practical implications.",
    "There are trade-offs between simplicity and performance here.",
    "Historical records provide useful context for modern interpretations.",
    "Recent advances have made this significantly more tractable.",
    "It is worth considering the second-order effects of this choice.",
    "The community has converged on a handful of standard techniques.",
    "Further experiments are needed to confirm these preliminary results.",
    "A number of open questions remain unresolved in this area.",
    "Practitioners often disagree about which metric matters most.",
    "The original motivation came from an unrelated engineering problem.",
    "Cost and latency constraints shape most real-world deployments.",
    "Early attempts were hampered by a lack of reliable measurement tools.",
    "Cross-disciplinary collaboration has accelerated progress in recent years.",
    "Smaller teams have found creative workarounds for limited resources.",
    "The literature on this topic spans several distinct research traditions.",
    "Long-term maintenance is often harder than the initial implementation.",
    "Edge cases tend to reveal the weaknesses of a given approach.",
    "Standardization efforts have made comparisons across studies easier.",
    "Public datasets have lowered the barrier to entry considerably.",
    "Skeptics point out that many results fail to replicate cleanly.",
    "Funding patterns have shifted noticeably over the last several years.",
    "Documentation quality varies widely across different implementations.",
]

LOW_QUALITY_SNIPPETS = [
    "!!! CLICK HERE !!! BUY NOW $$$ !!!! amazing deal amazing deal !!!",
    "asdkj asldkj alskdj alskdjal skdjalskdj aslkdj alskdj",
    "a a a a a a a a a a a a a a a a a a a a a a a a a a a",
    "###### ###### ###### %%%% $$$$ &&&& ++++ ==== >>>> <<<<",
]


def make_document(
    source_id: str | None = None,
    force_low_quality: bool = False,
    force_duplicate_of: str | None = None,
    rng: random.Random | None = None,
) -> dict:
    """Build a single synthetic raw document record.

    Pass a seeded ``rng`` (``random.Random(42)``) for reproducible corpora;
    the global ``random`` module is used otherwise (previous behaviour).
    """
    rng = rng or random
    source = source_id or rng.choice(SOURCES)
    doc_id = str(uuid.uuid4())

    if force_duplicate_of is not None:
        text = force_duplicate_of
    elif force_low_quality or rng.random() < 0.08:
        text = rng.choice(LOW_QUALITY_SNIPPETS) * rng.randint(1, 3)
    else:
        topic = rng.choice(_TOPICS)
        n_sent = rng.randint(6, 14)
        body = " ".join(rng.choice(_SENTENCES) for _ in range(n_sent))
        text = f"An overview of {topic}. {body}"

    return {
        "doc_id": doc_id,
        "source_id": source,
        "text": text,
        "ingested_at": time.time(),
    }


def make_near_duplicate(doc: dict, rng: random.Random | None = None) -> dict:
    """Produce a near-duplicate of an existing doc (minor edits) to exercise MinHash dedup."""
    words = doc["text"].split()
    if len(words) > 10:
        # drop a couple of words and swap one, simulating a re-post / mirrored crawl
        del words[3:5]
        words.insert(2, "additionally")
    new_text = " ".join(words)
    return {
        "doc_id": str(uuid.uuid4()),
        "source_id": (rng or random).choice(SOURCES),
        "text": new_text,
        "ingested_at": time.time(),
    }
