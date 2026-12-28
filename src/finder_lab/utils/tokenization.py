"""Tokenizers with character offsets.

``RegexTokenizer`` approximates sub-word token counts offline. A real model tokenizer (e.g. the
bge-m3 tokenizer) can be injected via ``HFTokenizer`` when the model is available on local disk.
"""

from __future__ import annotations

import re
from typing import Protocol

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_LEXICAL_RE = re.compile(r"[a-z0-9]+(?:[.,'&][a-z0-9]+)*")
_NUM_WITH_COMMAS = re.compile(r"^\d{1,3}(?:,\d{3})+(?:\.\d+)?$")

STOPWORDS = frozenset(
    ["a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "in", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to", "was", "were", "will", "with", "what", "which", "who", "how"]
)


class Tokenizer(Protocol):
    name: str

    def offsets(self, text: str) -> list[tuple[int, int]]: ...

    def count(self, text: str) -> int: ...


class RegexTokenizer:
    """Words and punctuation marks as tokens; deterministic and dependency-free."""

    name = "regex"

    def offsets(self, text: str) -> list[tuple[int, int]]:
        return [(m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]

    def count(self, text: str) -> int:
        return sum(1 for _ in _TOKEN_RE.finditer(text))


class HFTokenizer:
    """Wraps a Hugging Face fast tokenizer loaded from a *local* path (never downloads)."""

    def __init__(self, path: str):
        from transformers import AutoTokenizer  # optional dependency

        self._tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.name = f"hf:{path}"

    def offsets(self, text: str) -> list[tuple[int, int]]:
        enc = self._tok(text, add_special_tokens=False, return_offsets_mapping=True)
        return [(int(a), int(b)) for a, b in enc["offset_mapping"]]

    def count(self, text: str) -> int:
        return len(self._tok(text, add_special_tokens=False)["input_ids"])


def get_tokenizer(name: str = "regex") -> Tokenizer:
    if name == "regex":
        return RegexTokenizer()
    if name.startswith("hf:"):
        return HFTokenizer(name[3:])
    raise ValueError(f"Unknown tokenizer: {name}")


def lexical_tokens(text: str, remove_stopwords: bool = True) -> list[str]:
    """Lower-cased lexical tokens for BM25 / sparse indexing.

    Keeps tickers, IDs and decimals; thousand-separated numbers are normalised (``1,234`` ->
    ``1234``); other comma-joined tokens are split.
    """
    out: list[str] = []
    for tok in _LEXICAL_RE.findall(text.lower()):
        if _NUM_WITH_COMMAS.match(tok):
            parts = [tok.replace(",", "")]
        elif "," in tok:
            parts = [t for t in tok.split(",") if t]
        else:
            parts = [tok]
        for part in parts:
            if remove_stopwords and part in STOPWORDS:
                continue
            out.append(part)
    return out