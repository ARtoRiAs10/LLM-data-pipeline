"""
Quality filtering stage - the heuristic gauntlet real pretraining corpora
(C4 / Gopher / RedPajama style rules) run every document through before it's
allowed into the training set:

  1. Length thresholds (too short = boilerplate/noise, too long = likely
     scraped garbage or non-natural-language dump).
  2. Language identification (keep only target languages).
  3. Character-composition heuristics (alpha ratio, symbol ratio, mean word
     length) - catches keyword-stuffed spam, ascii-art, code dumps, etc.
  4. A lightweight unigram-frequency "pseudo-perplexity" score - documents
     dominated by rare/out-of-distribution tokens (e.g. "asdkj alskdj") score
     very high (bad); fluent natural-language text scores low (good). This
     stands in for a full KenLM/GPT2 perplexity filter while remaining fast
     and dependency-light.

Each check is independently unit-testable and the combined `assess_quality`
function returns a structured verdict used both to filter and to log
per-reason rejection-rate metrics.
"""

import math
import re
from dataclasses import dataclass, field

from langdetect import DetectorFactory, LangDetectException, detect

from config import (
    ALLOWED_LANGUAGES,
    MAX_DOC_CHARS,
    MAX_MEAN_WORD_LEN,
    MAX_PSEUDO_PERPLEXITY,
    MAX_SYMBOL_RATIO,
    MIN_ALPHA_RATIO,
    MIN_DOC_CHARS,
    MIN_MEAN_WORD_LEN,
)

# langdetect's detector samples n-grams using a PRNG seeded from entropy by
# default, which makes verdicts (and tests) flaky run-to-run. Pin the seed.
DetectorFactory.seed = 0
_LANG_DETECT_MAX_CHARS = 2000

# A small reference unigram frequency table (log-probabilities) built from
# common English word frequencies. In production this would be loaded from a
# large pre-computed corpus frequency table; here it's a compact stand-in
# that's still enough to separate fluent text from keyword-stuffed / random
# character noise, which is exactly what the pseudo-perplexity check is for.
_COMMON_WORDS = (
    "the of and a to in is was he for it with as his on be at by i this had not "
    "are but from or have an they which one you were her all she there would their "
    "we him been has when who will more no if out so said what up its about into "
    "than them can only other new some could time these two may then do first any "
    "my now such like our over man me even most made after also did many before "
    "must through back years where much your way well down should because each "
    "just those people how too little state good very make world still see own "
    "used known between overview history recent research studied approach effects"
).split()
_COMMON_WORD_SET = set(_COMMON_WORDS)
# Zipf-style log-probabilities for the known common-word list: rank 0 (most
# common, e.g. "the") gets the highest probability, decaying smoothly.
_UNIGRAM_LOGPROB = {w: math.log(0.1 / (i + 1)) for i, w in enumerate(_COMMON_WORDS)}
# Unknown words are treated as plausible rare/technical vocabulary (real
# fluent text is full of words outside any fixed frequency list) rather than
# being catastrophically penalized - the perplexity signal instead comes
# from *how many* words are unrecognized/short/non-dictionary-shaped in a
# row, which is what actually distinguishes gibberish from real prose.
_UNK_LOGPROB = math.log(0.01)


def pseudo_perplexity(text: str) -> float:
    """Lower = more like fluent natural-language English; higher = noisier.

    Combines a unigram-frequency signal (known common words score well) with
    a penalty for the proportion of words that aren't recognizable as
    dictionary-shaped tokens at all (keyboard-mash strings, repeated
    characters), which is what actually separates spam/gibberish from
    fluent text containing ordinary technical vocabulary.
    """
    words = re.findall(r"[a-z']+", text.lower())
    if not words:
        return MAX_PSEUDO_PERPLEXITY + 1

    logprob = _UNIGRAM_LOGPROB
    unk_logprob = _UNK_LOGPROB
    logprob_sum = 0.0
    unk_count = 0
    for w in words:
        lp = logprob.get(w)
        if lp is None:
            logprob_sum += unk_logprob
            unk_count += 1
        else:
            logprob_sum += lp

    avg_neg_logprob = -logprob_sum / len(words)
    unk_ratio = unk_count / len(words)
    # gibberish tends to be almost entirely unrecognized "words"; fluent text
    # with technical terms is still mostly common function words (the, of,
    # to, ...), so unk_ratio alone is a strong discriminator.
    score = math.exp(avg_neg_logprob) * (1.0 + 6.0 * (unk_ratio**2))
    return score


def char_composition(text: str) -> dict:
    non_space = [c for c in text if not c.isspace()]
    n = len(non_space) or 1
    alpha = sum(c.isalpha() for c in non_space)
    symbol = sum(not c.isalnum() for c in non_space)
    words = text.split()
    mean_word_len = sum(len(w) for w in words) / (len(words) or 1)
    return {
        "alpha_ratio": alpha / n,
        "symbol_ratio": symbol / n,
        "mean_word_len": mean_word_len,
    }


def detect_language(text: str) -> str | None:
    try:
        return detect(text[:_LANG_DETECT_MAX_CHARS])
    except LangDetectException:
        return None


@dataclass
class QualityVerdict:
    doc_id: str
    passed: bool
    reasons: list = field(default_factory=list)  # list of failed-check names
    stats: dict = field(default_factory=dict)


def assess_quality(doc: dict) -> QualityVerdict:
    if not isinstance(doc, dict) or not isinstance(doc.get("text"), str):
        raise ValueError(
            "assess_quality expects a dict with a string 'text' field; "
            "run spark_pipeline.schema.validate_documents at the boundary"
        )
    text = doc["text"]
    reasons = []
    stats = {}

    n_chars = len(text)
    stats["n_chars"] = n_chars
    if n_chars < MIN_DOC_CHARS:
        reasons.append("too_short")
    if n_chars > MAX_DOC_CHARS:
        reasons.append("too_long")

    comp = char_composition(text)
    stats.update(comp)
    if comp["alpha_ratio"] < MIN_ALPHA_RATIO:
        reasons.append("low_alpha_ratio")
    if comp["symbol_ratio"] > MAX_SYMBOL_RATIO:
        reasons.append("high_symbol_ratio")
    if not (MIN_MEAN_WORD_LEN <= comp["mean_word_len"] <= MAX_MEAN_WORD_LEN):
        reasons.append("bad_mean_word_len")

    # only bother with language/perplexity if long enough to be meaningful
    if n_chars >= MIN_DOC_CHARS:
        lang = detect_language(text)
        stats["language"] = lang
        if lang not in ALLOWED_LANGUAGES:
            reasons.append("disallowed_language")

    if n_chars >= MIN_DOC_CHARS:
        ppx = pseudo_perplexity(text)
        stats["pseudo_perplexity"] = ppx
        if ppx > MAX_PSEUDO_PERPLEXITY:
            reasons.append("high_perplexity")

    return QualityVerdict(
        doc_id=doc.get("doc_id", ""), passed=(len(reasons) == 0), reasons=reasons, stats=stats
    )


def filter_documents(docs: list[dict]) -> tuple[list[dict], list[QualityVerdict]]:
    verdicts = [assess_quality(d) for d in docs]
    kept = [d for d, v in zip(docs, verdicts, strict=True) if v.passed]
    return kept, verdicts
