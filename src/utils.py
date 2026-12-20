"""Shared helpers for reproducible downloads and reports."""

import hashlib
import json
import urllib.request
from collections.abc import Iterable
from pathlib import Path


def fetch_verified(url: str, path: Path, sha256: str) -> Path:
    """Return ``path``, downloading it first if absent, after checking its SHA-256.

    An existing file is never overwritten; a checksum mismatch raises ValueError.
    """
    if path.exists():
        content = path.read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=60) as response:
            content = response.read()
    actual = hashlib.sha256(content).hexdigest()
    if actual != sha256:
        raise ValueError(f"{path.name}: expected SHA-256 {sha256}, got {actual}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return path


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
