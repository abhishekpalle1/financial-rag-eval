from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

_ID_SEP = "::"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: str | Path, block_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(block_size), b""):
            h.update(block)
    return h.hexdigest()


def stable_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def hash_obj(obj: Any, length: int = 16) -> str:
    """Deterministic short hash of any JSON-serialisable object."""
    return sha256_text(stable_json(obj))[:length]


def stable_id(*parts: Any, length: int = 16) -> str:
    return sha256_text(_ID_SEP.join(str(p) for p in parts))[:length]