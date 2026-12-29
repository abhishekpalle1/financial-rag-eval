"""Map FinDER reference passages to filing character spans.

1. Candidate filings are found with a sampled word-shingle index (no gold company/year labels).
2. Exact matching on an alphanumeric-only, lower-cased stream (robust to whitespace, ASCII table
   alignment vs. Markdown pipes, and ``$``/``%`` cell splits). Offsets map back to the source.
3. Fuzzy candidates: long reference segments are anchored exactly; if anchors cover enough of the
   reference inside a compact window the span is proposed as ``FUZZY`` and must be reviewed.
4. Everything else is explicitly ``AMBIGUOUS`` or ``UNMAPPED``; never silently dropped.
"""

from __future__ import annotations

import random
import re
import zlib
from collections import Counter, OrderedDict, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

from finder_lab.config import MappingConfig
from finder_lab.schemas import Filing, Gold, MappingStatus, Span

ALNUM_RUN = re.compile(r"[^\W_]+", re.UNICODE)  # also the content unit of span coverage
_ALNUM_RUN = ALNUM_RUN
_SEGMENT_SPLIT = re.compile(r"\n+|(?<=[.;:])\s+")
_SHINGLE_SAMPLE_MOD = 8
MIN_REFERENCE_CHARS = 20


def normalize_with_offsets(text: str) -> tuple[str, np.ndarray]:
    """Lower-cased alphanumeric stream plus original offset of every kept character."""
    pieces: list[str] = []
    offsets: list[np.ndarray] = []
    for m in _ALNUM_RUN.finditer(text):
        pieces.append(m.group(0).lower())
        offsets.append(np.arange(m.start(), m.end(), dtype=np.int64))
    if not pieces:
        return "", np.zeros(0, dtype=np.int64)
    norm = "".join(pieces)
    idx = np.concatenate(offsets)
    if len(norm) != len(idx):  # lower() changed length (rare Unicode); fall back per character
        chars, keep = [], []
        for i, ch in enumerate(text):
            if ch.isalnum():
                chars.append(ch.lower()[0])
                keep.append(i)
        return "".join(chars), np.asarray(keep, dtype=np.int64)
    return norm, idx


def normalize(text: str) -> str:
    return "".join(m.group(0).lower() for m in _ALNUM_RUN.finditer(text))


def _words(text: str) -> list[str]:
    return [m.group(0).lower() for m in _ALNUM_RUN.finditer(text)]


def _shingle_hashes(words: list[str], n: int, sample: bool) -> np.ndarray:
    if len(words) < n:
        return np.zeros(0, dtype=np.uint32)
    hashes = np.fromiter(
        (zlib.crc32(" ".join(words[i : i + n]).encode("utf-8")) for i in range(len(words) - n + 1)),
        dtype=np.uint32,
    )
    return hashes[hashes % _SHINGLE_SAMPLE_MOD == 0] if sample else hashes


class ShingleIndex:
    """Sampled shingle hash -> filing index, stored as sorted numpy arrays."""

    def __init__(self, filings: list[Filing], n: int):
        self.n = n
        all_h: list[np.ndarray] = []
        all_f: list[np.ndarray] = []
        for fi, f in enumerate(filings):
            h = np.unique(_shingle_hashes(_words(f.text), n, sample=True))
            all_h.append(h)
            all_f.append(np.full(len(h), fi, dtype=np.int32))
        hashes = np.concatenate(all_h) if all_h else np.zeros(0, dtype=np.uint32)
        fids = np.concatenate(all_f) if all_f else np.zeros(0, dtype=np.int32)
        order = np.argsort(hashes, kind="stable")
        self.hashes = hashes[order]
        self.fids = fids[order]

    def candidates(self, text: str, top: int) -> list[int]:
        q = np.unique(_shingle_hashes(_words(text), self.n, sample=True))
        votes: Counter[int] = Counter()
        for h in q:
            lo = np.searchsorted(self.hashes, h, side="left")
            hi = np.searchsorted(self.hashes, h, side="right")
            votes.update(self.fids[lo:hi].tolist())
        return [fi for fi, _ in votes.most_common(top)]


class _NormCache:
    def __init__(self, filings: list[Filing], size: int = 64):
        self.filings = filings
        self.size = size
        self._cache: OrderedDict[int, tuple[str, np.ndarray]] = OrderedDict()

    def get(self, fi: int) -> tuple[str, np.ndarray]:
        if fi in self._cache:
            self._cache.move_to_end(fi)
            return self._cache[fi]
        value = normalize_with_offsets(self.filings[fi].text)
        self._cache[fi] = value
        if len(self._cache) > self.size:
            self._cache.popitem(last=False)
        return value


def _find_all(haystack: str, needle: str) -> list[int]:
    out, pos = [], haystack.find(needle)
    while pos != -1:
        out.append(pos)
        pos = haystack.find(needle, pos + 1)
    return out


def _to_span(idx: np.ndarray, pos: int, length: int) -> Span:
    return Span(start=int(idx[pos]), end=int(idx[pos + length - 1]) + 1)


@dataclass
class EvidenceMapper:
    filings: list[Filing]
    cfg: MappingConfig

    def __post_init__(self) -> None:
        self.index = ShingleIndex(self.filings, self.cfg.shingle_size)
        self.cache = _NormCache(self.filings)

    def _candidate_ids(self, reference: str) -> list[int]:
        cands = self.index.candidates(reference, self.cfg.candidate_filings)
        return cands if cands else list(range(len(self.filings)))

    def map_reference(self, query_id: str, ref_index: int, reference: str) -> Gold:
        evidence_id = f"{query_id}:{ref_index}"
        base = {"query_id": query_id, "evidence_id": evidence_id, "reference_text": reference}
        nref = normalize(reference)
        if len(nref) < MIN_REFERENCE_CHARS:
            return Gold(**base, mapping_status=MappingStatus.UNMAPPED)

        cand = self._candidate_ids(reference)
        exact: dict[int, list[int]] = {}
        for fi in cand:
            norm, _ = self.cache.get(fi)
            hits = _find_all(norm, nref)
            if hits:
                exact[fi] = hits
        if exact:
            fi = next(f for f in cand if f in exact)
            _, idx = self.cache.get(fi)
            spans = [_to_span(idx, p, len(nref)) for p in exact[fi]]
            status = MappingStatus.EXACT if len(exact) == 1 else MappingStatus.AMBIGUOUS
            return Gold(
                **base,
                filing_id=self.filings[fi].filing_id,
                source_spans=spans,
                mapping_status=status,
                mapping_score=1.0,
                candidate_filing_ids=[self.filings[f].filing_id for f in exact],
            )

        best = self._fuzzy(nref, reference, cand)
        if best is not None:
            fi, span, coverage = best
            return Gold(
                **base,
                filing_id=self.filings[fi].filing_id,
                source_spans=[span],
                mapping_status=MappingStatus.FUZZY,
                mapping_score=round(coverage, 4),
                candidate_filing_ids=[self.filings[f].filing_id for f in cand[:5]],
            )
        return Gold(
            **base,
            mapping_status=MappingStatus.UNMAPPED,
            candidate_filing_ids=[self.filings[f].filing_id for f in cand[:5]],
        )

    def _fuzzy(
        self, nref: str, reference: str, cand: list[int]
    ) -> tuple[int, Span, float] | None:
        segments = [normalize(s) for s in _SEGMENT_SPLIT.split(reference)]
        segments = [s for s in segments if len(s) >= self.cfg.min_anchor_chars]
        if not segments:
            return None
        best: tuple[int, Span, float] | None = None
        for fi in cand:
            norm, idx = self.cache.get(fi)
            anchors: list[tuple[int, int]] = []
            cursor = 0
            for seg in segments:
                pos = norm.find(seg, cursor)
                if pos == -1:
                    pos = norm.find(seg)
                if pos != -1:
                    anchors.append((pos, pos + len(seg)))
                    cursor = pos + len(seg)
            if not anchors:
                continue
            coverage = sum(e - s for s, e in anchors) / len(nref)
            lo, hi = min(s for s, _ in anchors), max(e for _, e in anchors)
            if coverage < self.cfg.fuzzy_min_coverage:
                continue
            if (hi - lo) > self.cfg.fuzzy_max_span_ratio * len(nref):
                continue
            span = Span(start=int(idx[lo]), end=int(idx[hi - 1]) + 1)
            if best is None or coverage > best[2]:
                best = (fi, span, min(coverage, 1.0))
        return best

    def map_all(self, references: dict[str, list[str]]) -> list[Gold]:
        out: list[Gold] = []
        for qid in sorted(references):
            for i, ref in enumerate(references[qid]):
                out.append(self.map_reference(qid, i, ref))
        return out


def apply_reviews(gold: list[Gold], reviews: Iterable[dict[str, Any]]) -> list[Gold]:
    """Apply human review decisions ``{"evidence_id": ..., "accept": bool}`` to fuzzy matches."""
    decisions = {r["evidence_id"]: bool(r["accept"]) for r in reviews}
    out = []
    for g in gold:
        if g.evidence_id in decisions:
            g = g.model_copy(deep=True)
            g.reviewed = True
            if not decisions[g.evidence_id]:
                g.mapping_status = MappingStatus.UNMAPPED
                g.source_spans = []
        out.append(g)
    return out


def mapping_report(gold: list[Gold], categories: dict[str, str | None]) -> dict[str, Any]:
    by_status = Counter(g.mapping_status.value for g in gold)
    by_cat: dict[str, Counter[str]] = defaultdict(Counter)
    for g in gold:
        by_cat[str(categories.get(g.query_id))][g.mapping_status.value] += 1
    return {
        "n_references": len(gold),
        "by_status": dict(by_status),
        "by_category": {k: dict(v) for k, v in sorted(by_cat.items())},
    }


def audit_sample(
    gold: list[Gold],
    filings_by_id: dict[str, Filing],
    categories: dict[str, str | None],
    per_category: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministic stratified sample (category x status) for manual mapping audits."""
    groups: dict[tuple[str, str], list[Gold]] = defaultdict(list)
    for g in gold:
        groups[(str(categories.get(g.query_id)), g.mapping_status.value)].append(g)
    rng = random.Random(seed)
    rows = []
    for key in sorted(groups):
        items = sorted(groups[key], key=lambda g: g.evidence_id)
        for g in rng.sample(items, min(per_category, len(items))):
            matched = None
            if g.filing_id and g.source_spans:
                s = g.source_spans[0]
                matched = filings_by_id[g.filing_id].text[s.start : s.end][:600]
            rows.append(
                {
                    "category": key[0],
                    "mapping_status": key[1],
                    "evidence_id": g.evidence_id,
                    "filing_id": g.filing_id,
                    "mapping_score": g.mapping_score,
                    "reference_text": g.reference_text[:600],
                    "matched_text": matched,
                    "accept": None,
                }
            )
    return rows