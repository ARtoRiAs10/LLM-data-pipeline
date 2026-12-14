"""Pure data-loading helpers for the Streamlit dashboard.

Extracted from ``app.py`` so they are unit-testable without launching
Streamlit (importing ``app`` executes UI code). Malformed JSONL lines are
skipped and counted instead of crashing the whole dashboard -- metrics
files are append-only logs written by other processes and may contain a
torn final line after a crash mid-append.
"""

from __future__ import annotations

import glob
import json
import os

import pandas as pd


def load_jsonl(path: str) -> tuple[pd.DataFrame, int]:
    """Return (rows, n_skipped_malformed_lines) for a JSONL file."""
    if not os.path.exists(path):
        return pd.DataFrame(), 0
    rows, skipped = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                skipped += 1
    return pd.DataFrame(rows), skipped


def load_lineage(shards_dir: str) -> tuple[pd.DataFrame, int]:
    """Return (lineage rows, n_skipped_unreadable_sidecars)."""
    rows, skipped = [], 0
    for path in glob.glob(os.path.join(shards_dir, "*.lineage.json")):
        try:
            with open(path, encoding="utf-8") as f:
                rows.append(json.load(f))
        except (OSError, json.JSONDecodeError):
            skipped += 1
    return pd.DataFrame(rows), skipped
