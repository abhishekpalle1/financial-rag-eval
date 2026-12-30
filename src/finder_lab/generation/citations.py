"""Inline citation parsing ([Ref 1], [Ref 2, 3]) and citation alignment with mapped gold evidence."""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence
from typing import Any

from finder_lab.generation.prompts import ContextItem

CITATION_RE = re.compile(r"\[\s*Refs?\s*(?:ID:?\s*)?(\d+(?:\s*(?:,|and|&)\s*(?:Ref\s*)?\d+)*)\s*\]", re.I)
_SENTENCES = re.compile(r"(?<=[.!?])\s+(?=[A-Z$(\d])")


def parse_citations(text: str) -> list[int]:
    ids: dict[int, None] = {}
    for m in CITATION_RE.finditer(text):
        for n in re.findall(r"\d+", m.group(1)):
            ids[int(n)] = None
    return list(ids)


def strip_citations(text: str) -> str:
    return CITATION_RE.sub("", text)


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCES.split(text.strip()) if s.strip()]


def cited_sentence_ratio(text: str) -> float:
    sents = sentences(text)
    if not sents:
        return 0.0
    return sum(bool(CITATION_RE.search(s)) for s in sents) / len(sents)


def citation_alignment(
    cited_ref_ids: Sequence[int],
    context: Sequence[ContextItem],
    gold_chunk_ids: Collection[str],
) -> dict[str, Any]:
    """Gold-evidence alignment of the references an answer cites (NOT claim-level support).

    ``cited`` = distinct cited Ref IDs, valid or not. A valid ref is aligned when a chunk whose text
    was actually supplied under it (``ContextItem.supplied``: trimmed-away neighbours excluded) is a
    mapped gold-evidence chunk; invalid IDs count as non-aligned. ``citation_alignment`` =
    aligned / cited, ``None`` when nothing is cited."""
    by_ref = {c.ref_id: c for c in context}
    gold = frozenset(gold_chunk_ids)
    cited = list(dict.fromkeys(cited_ref_ids))
    invalid = [r for r in cited if r not in by_ref]
    aligned = [r for r in cited if r in by_ref and gold.intersection(by_ref[r].supplied)]
    return {
        "cited_refs": cited,
        "invalid_refs": invalid,
        "aligned_refs": aligned,
        "n_cited": len(cited),
        "n_valid": len(cited) - len(invalid),
        "citation_alignment": len(aligned) / len(cited) if cited else None,
    }
