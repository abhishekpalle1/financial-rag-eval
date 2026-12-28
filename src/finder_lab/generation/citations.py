"""Inline citation parsing ([Ref 1], [Ref 2, 3]) and citation precision/recall vs mapped gold."""

from __future__ import annotations

import re
from collections.abc import Sequence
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


def citation_metrics(
    cited_ref_ids: Sequence[int],
    context: Sequence[ContextItem],
    gold_evidence_chunks: Sequence[Sequence[str]],
) -> dict[str, Any]:
    """precision = valid cited refs that contain a gold-relevant chunk / cited refs;
    recall = gold evidence items supported by >= 1 cited ref / evidence items;
    invalid refs (not in context) count as mis-citations."""
    by_ref = {c.ref_id: c for c in context}
    cited = list(dict.fromkeys(cited_ref_ids))
    invalid = [r for r in cited if r not in by_ref]
    relevant_refs = []
    covered = 0
    for chunks in gold_evidence_chunks:
        gold = frozenset(chunks)
        if any(gold.intersection(by_ref[r].chunk_ids) for r in cited if r in by_ref):
            covered += 1
    for r in cited:
        if r in by_ref and any(
            frozenset(g).intersection(by_ref[r].chunk_ids) for g in gold_evidence_chunks
        ):
            relevant_refs.append(r)
    n_ev = len(gold_evidence_chunks)
    return {
        "n_cited": len(cited),
        "invalid_refs": invalid,
        "citation_precision": len(relevant_refs) / len(cited) if cited else 0.0,
        "citation_recall": covered / n_ev if n_ev else None,
        "miscitation_rate": (len(cited) - len(relevant_refs)) / len(cited) if cited else 0.0,
    }