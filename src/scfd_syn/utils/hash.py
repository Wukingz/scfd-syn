"""Hashing utilities for dedup and caching."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def hash_string(text: str, *, algorithm: str = "sha256") -> str:
    h = hashlib.new(algorithm)
    h.update(text.encode("utf-8"))
    return h.hexdigest()


def hash_file(path: Path, *, algorithm: str = "sha256", chunk_size: int = 8192) -> str:
    h = hashlib.new(algorithm)
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def hash_record(record: dict[str, Any], *, algorithm: str = "sha256") -> str:
    """Deterministic hash of a dict (sorted-key JSON serialization)."""
    canonical = json.dumps(record, sort_keys=True, ensure_ascii=False)
    return hash_string(canonical, algorithm=algorithm)
