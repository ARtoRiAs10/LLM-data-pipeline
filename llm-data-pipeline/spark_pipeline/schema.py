"""Boundary schema validation for raw documents (OWASP input validation).

Raw JSONL/Kafka records are untrusted input. ``validate_documents`` splits a
batch into schema-valid documents and quarantined records with machine-
readable reasons, instead of letting a malformed record crash the whole
pipeline run with a ``KeyError`` deep inside a later stage. Quarantined
records are counted in run metrics -- never silently dropped (Module E).
"""

from __future__ import annotations

import re

from config import MAX_DOC_CHARS

_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*$")
_SAFE_SOURCE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}$")
MAX_DOC_ID_LEN = 128


def is_safe_id(value) -> bool:
    """True if ``value`` is safe to use as a file-name component / id."""
    return (
        isinstance(value, str)
        and 0 < len(value) <= MAX_DOC_ID_LEN
        and ".." not in value
        and bool(_SAFE_ID.match(value))
    )


def validate_doc(doc) -> list[str]:
    """Return a list of schema-violation reasons ([] == valid)."""
    if not isinstance(doc, dict):
        return ["not_an_object"]
    reasons: list[str] = []
    doc_id = doc.get("doc_id")
    if not is_safe_id(doc_id):
        reasons.append("invalid_doc_id")
    source_id = doc.get("source_id")
    if not (isinstance(source_id, str) and _SAFE_SOURCE.match(source_id)):
        reasons.append("invalid_source_id")
    text = doc.get("text")
    if not isinstance(text, str):
        reasons.append("invalid_text_type")
    elif len(text) > MAX_DOC_CHARS:
        # Hard input-size cap (OWASP): refuse oversized payloads before any
        # downstream stage allocates work proportional to them.
        reasons.append("text_too_large")
    ingested_at = doc.get("ingested_at")
    if ingested_at is not None and not isinstance(ingested_at, (int, float)):
        reasons.append("invalid_ingested_at")
    return reasons


def validate_documents(docs) -> tuple[list[dict], list[dict]]:
    """Split ``docs`` into (valid, quarantined=[{doc, reasons}])."""
    valid: list[dict] = []
    quarantined: list[dict] = []
    for doc in docs:
        reasons = validate_doc(doc)
        if reasons:
            quarantined.append({"doc": doc, "reasons": reasons})
        else:
            valid.append(doc)
    return valid, quarantined
