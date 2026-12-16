"""Download + checksum verification for the three cohorts.

Implementation delegates to ``scripts/00_download_data.sh`` for anything
that involves hitting the network; this module only validates once the
files are on disk.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

__all__ = ["verify_checksums", "sha256_file"]


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def verify_checksums(manifest: str | Path, root: str | Path) -> list[tuple[str, bool, str]]:
    """Check every file listed in a ``SHA256  path`` manifest. Returns rows
    of (path, ok, actual_hash)."""
    out: list[tuple[str, bool, str]] = []
    root = Path(root)
    with open(manifest, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            expected, _, rel = line.partition("  ")
            fpath = root / rel
            if not fpath.exists():
                out.append((rel, False, ""))
                continue
            actual = sha256_file(fpath)
            out.append((rel, actual.lower() == expected.lower(), actual))
    return out
