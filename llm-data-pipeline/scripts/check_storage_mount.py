"""Verify a (possibly network/object-storage-backed) data root is usable.

Run this after mounting shared storage (S3/GCS/R2 via fuse, EFS, Filestore,
JuiceFS, NFS, or a plain local disk) and BEFORE the first pipeline run:

    PIPELINE_ROOT=/mnt/llm-data python scripts/check_storage_mount.py
    python scripts/check_storage_mount.py /mnt/llm-data

Checks: root exists, is writable, survives write->fsync->rename (the
pipeline's atomic shard/lineage writes depend on same-device rename), and
that <root>/data shares the same device. Exit 0 = safe to deploy, 1 = fix.
"""

from __future__ import annotations

import os
import sys
import uuid


def check(root: str) -> list[tuple[bool, str]]:
    results: list[tuple[bool, str]] = []
    results.append((os.path.isdir(root), f"root exists and is a directory: {root}"))
    if not os.path.isdir(root):
        return results
    results.append((os.access(root, os.W_OK), "root is writable"))
    probe = os.path.join(root, f".storage-probe-{uuid.uuid4().hex[:8]}.tmp")
    final = probe + ".final"
    try:
        with open(probe, "w", encoding="utf-8") as f:
            f.write("llm-pipeline storage probe\n")
            f.flush()
            os.fsync(f.fileno())
        results.append((os.path.exists(probe), "write+fsync succeeded"))
        os.replace(probe, final)  # same-dir rename: atomic on POSIX/fuse mounts
        with open(final, encoding="utf-8") as f:
            ok = f.read().startswith("llm-pipeline storage probe")
        results.append((ok, "atomic rename + read-back succeeded"))
    except OSError as exc:
        results.append((False, f"write/rename failed: {exc}"))
    finally:
        for path in (probe, final):
            try:
                os.unlink(path)
            except OSError:
                pass
    data_dir = os.path.join(root, "data")
    if os.path.isdir(data_dir):
        same = os.stat(root).st_dev == os.stat(data_dir).st_dev
        results.append(
            (
                same,
                "data/ is on the same device as root "
                "(cross-device renames would break atomic writes)",
            )
        )
    return results


def main(argv: list[str]) -> int:
    root = argv[1] if len(argv) > 1 else os.environ.get("PIPELINE_ROOT", ".")
    root = os.path.abspath(root)
    results = check(root)
    for ok, msg in results:
        print(f"{'PASS' if ok else 'FAIL'}  {msg}")
    failed = [m for ok, m in results if not ok]
    verdict = "OK - safe for pipeline data" if not failed else f"{len(failed)} problem(s)"
    print(f"\n{root}: {verdict}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
