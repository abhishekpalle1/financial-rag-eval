"""Chunk-level qrels and span-level reference coverage from span-mapped gold evidence.

**Chunk relevance** (Recall/Precision/nDCG/MRR/Hit/MAP): a chunk is relevant to an evidence item
when it comes from the evidence's filing and overlaps one of its source spans by at least
``min(min_overlap_chars, span length)`` characters. Evidence that is unmapped, unreviewed-fuzzy (by
policy), ambiguous (by policy), whose filing is not in the index or that no chunk overlaps is
excluded from chunk-metric denominators and reported with a reason.

**Reference coverage** (PartialCov/Cov/AllEv, metric schema 2): every gold reference of a query is
kept. A mapped reference is measured in *content characters* (alphanumeric characters, the same
normalization the evidence mapper matches on) of its canonical span in ``Filing.text``; whitespace,
punctuation and Markdown table pipes are ignored, so the gaps between blocks or table rows that no
chunk contains cannot block full coverage. A retrieved chunk contributes the content characters of
its own ``[start, end)`` source range inside the reference (filing identity must match). Layout
table parts after the first also contribute the table's unit line and header row, which they repeat
verbatim, but only after that prefix is validated character-for-character against the filing text.
Enrichment headers live only in ``enriched_text`` and never contribute. When the exact mapper found
the reference text at several places in the same filing, each occurrence is an alternative
location and the best-covered occurrence counts. References whose mapping failed
(``MAPPING_FAILURE_REASONS``) stay in the denominator with zero coverage.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from itertools import accumulate

from finder_lab.config import QrelsConfig
from finder_lab.ingestion.evidence_mapping import ALNUM_RUN
from finder_lab.schemas import Chunk, Gold, MappingStatus

Interval = tuple[int, int]

MAPPING_FAILURE_REASONS = frozenset(
    {"unmapped", "fuzzy_unreviewed", "fuzzy_excluded", "ambiguous", "zero_length"}
)


@dataclass
class EvidenceQrel:
    evidence_id: str
    filing_id: str
    status: str
    chunk_ids: list[str]
    best_coverage: float  # max fraction of the evidence span(s) inside a single chunk


def union_length(intervals: list[Interval]) -> int:
    total, cur_lo, cur_hi = 0, None, None
    for lo, hi in sorted(intervals):
        if cur_hi is None or lo > cur_hi:
            if cur_hi is not None:
                total += cur_hi - cur_lo
            cur_lo, cur_hi = lo, hi
        else:
            cur_hi = max(cur_hi, hi)
    if cur_hi is not None:
        total += cur_hi - cur_lo
    return total


@dataclass
class SpanOccurrence:
    """One source location of a reference; intervals are in content-character index space."""

    start: int
    end: int
    n_chars: int
    chunk_intervals: dict[str, list[Interval]] = field(default_factory=dict)

    def covered(self, retrieved: Collection[str]) -> int:
        ivs = [iv for cid, ivl in self.chunk_intervals.items() if cid in retrieved for iv in ivl]
        return union_length(ivs)


@dataclass
class ReferenceCoverage:
    evidence_id: str
    filing_id: str | None
    status: str
    failure_reason: str | None = None  # set => mapping failed; zero measured coverage
    basis: str = "none"  # "alnum" (filing text available), "raw" (span characters) or "none"
    occurrences: list[SpanOccurrence] = field(default_factory=list)

    @property
    def mapped(self) -> bool:
        return self.failure_reason is None

    @property
    def n_chars(self) -> int:
        return max((o.n_chars for o in self.occurrences), default=0)

    def coverage(self, retrieved: Collection[str]) -> tuple[float, bool]:
        """(fraction of content characters covered, completely covered) by ``retrieved``."""
        best, complete = 0.0, False
        if not self.mapped:
            return best, complete
        for occ in self.occurrences:
            if occ.n_chars <= 0:
                continue
            got = occ.covered(retrieved)
            best = max(best, got / occ.n_chars)
            complete = complete or got >= occ.n_chars
        return (1.0 if complete else best), complete


@dataclass
class QueryQrels:
    query_id: str
    evidence: list[EvidenceQrel] = field(default_factory=list)
    excluded: list[tuple[str, str]] = field(default_factory=list)  # (evidence_id, reason)
    references: list[ReferenceCoverage] = field(default_factory=list)

    @property
    def relevant(self) -> list[str]:
        return list(dict.fromkeys(c for e in self.evidence for c in e.chunk_ids))

    @property
    def gold_filing_ids(self) -> list[str]:
        return list(dict.fromkeys(e.filing_id for e in self.evidence))

    @property
    def evaluable(self) -> bool:
        """Has chunk-level relevance labels (needed for Recall/Precision/nDCG/MRR/Hit/MAP)."""
        return bool(self.evidence)

    @property
    def coverage_evaluable(self) -> bool:
        """Has at least one gold reference (mapped or not) for PartialCov/Cov/AllEv."""
        return bool(self.references)


class _ContentIndex:
    """Ranks source offsets by the number of content characters before them inside one span."""

    def __init__(self, text: str | None, start: int, end: int):
        if text is None:
            self.starts, self.ends = [start], [max(end, start)]
        else:
            runs = [(m.start(), m.end()) for m in ALNUM_RUN.finditer(text, start, end)]
            self.starts = [s for s, _ in runs]
            self.ends = [e for _, e in runs]
        self.cum = list(accumulate((e - s for s, e in zip(self.starts, self.ends, strict=True)),
                                   initial=0))

    @property
    def total(self) -> int:
        return self.cum[-1]

    def rank(self, x: int) -> int:
        i = bisect_right(self.starts, x) - 1
        if i < 0:
            return 0
        return self.cum[i] + min(x, self.ends[i]) - self.starts[i]


def _validated_table_prefix(c: Chunk, text: str | None) -> Interval | None:
    """Source range of the unit line + header row repeated at the top of a later table part."""
    if text is None or not c.metadata.get("table_part") or not c.parent_id:
        return None
    if "#tbl" not in c.parent_id:
        return None
    plen = len(c.text) - (c.end - c.start) - 1
    if plen <= 0:
        return None
    try:
        table_start = int(c.parent_id.rsplit("#tbl", 1)[1].split("-", 1)[0])
    except ValueError:
        return None
    if (
        c.text[plen] != "\n"
        or c.text[plen + 1 :] != text[c.start : c.end]
        or c.text[:plen] != text[table_start : table_start + plen]
    ):
        return None
    return (table_start, table_start + plen)


def chunk_source_segments(c: Chunk, text: str | None = None) -> list[Interval]:
    """Source ranges of ``Filing.text`` whose content a chunk carries (never the enrichment
    header)."""
    segs: list[Interval] = [(c.start, c.end)]
    prefix = _validated_table_prefix(c, text)
    if prefix is not None:
        segs.append(prefix)
    return segs


def _reference_coverage(
    g: Gold,
    chunks: list[Chunk],
    text: str | None,
    segments: dict[str, list[Interval]],
) -> ReferenceCoverage:
    ref = ReferenceCoverage(g.evidence_id, g.filing_id, g.mapping_status.value,
                            basis="raw" if text is None else "alnum")
    for span in g.source_spans:
        if span.end <= span.start:
            continue
        idx = _ContentIndex(text, span.start, span.end)
        occ = SpanOccurrence(span.start, span.end, idx.total)
        if occ.n_chars:
            for c in chunks:
                if c.chunk_id not in segments:
                    segments[c.chunk_id] = chunk_source_segments(c, text)
                ivs = []
                for a, b in segments[c.chunk_id]:
                    lo, hi = idx.rank(max(a, span.start)), idx.rank(min(b, span.end))
                    if hi > lo:
                        ivs.append((lo, hi))
                if ivs:
                    occ.chunk_intervals[c.chunk_id] = ivs
        ref.occurrences.append(occ)
    if not any(o.n_chars for o in ref.occurrences):
        ref.failure_reason = "zero_length"
    return ref


def exclusion_reason(g: Gold, cfg: QrelsConfig) -> str | None:
    status = g.mapping_status
    if status == MappingStatus.UNMAPPED or not g.filing_id or not g.source_spans:
        return "unmapped"
    if status == MappingStatus.FUZZY:
        if cfg.fuzzy_policy == "exclude" or (cfg.fuzzy_policy == "reviewed_only" and not g.reviewed):
            return "fuzzy_unreviewed" if not g.reviewed else "fuzzy_excluded"
    if status == MappingStatus.AMBIGUOUS and not cfg.include_ambiguous:
        return "ambiguous"
    return None


def build_qrels(
    gold: list[Gold],
    chunks: list[Chunk],
    cfg: QrelsConfig,
    query_ids: list[str] | None = None,
    filing_texts: Mapping[str, str] | None = None,
) -> dict[str, QueryQrels]:
    """``filing_texts`` (``filing_id`` -> ``Filing.text``) enables content-character coverage and
    table-prefix validation; without it coverage falls back to raw span characters."""
    by_filing: dict[str, list[Chunk]] = defaultdict(list)
    for c in chunks:
        by_filing[c.filing_id].append(c)
    segments: dict[str, list[Interval]] = {}
    out: dict[str, QueryQrels] = {}
    for qid in query_ids or []:
        out[qid] = QueryQrels(qid)
    for g in gold:
        if query_ids is not None and g.query_id not in out:
            continue
        q = out.setdefault(g.query_id, QueryQrels(g.query_id))
        reason = exclusion_reason(g, cfg)
        if reason is not None:
            q.references.append(ReferenceCoverage(g.evidence_id, g.filing_id,
                                                  g.mapping_status.value, failure_reason=reason))
            q.excluded.append((g.evidence_id, reason))
            continue
        text = filing_texts.get(g.filing_id) if filing_texts is not None else None
        ref = _reference_coverage(g, by_filing.get(g.filing_id, []), text, segments)
        q.references.append(ref)
        if not ref.mapped:
            q.excluded.append((g.evidence_id, ref.failure_reason or "zero_length"))
            continue
        if g.filing_id not in by_filing:
            q.excluded.append((g.evidence_id, "filing_not_indexed"))
            continue
        total = sum(s.end - s.start for s in g.source_spans) or 1
        rel: list[str] = []
        best = 0.0
        for c in by_filing[g.filing_id]:
            covered = 0
            hit = False
            for s in g.source_spans:
                ov = min(c.end, s.end) - max(c.start, s.start)
                if ov <= 0:
                    continue
                covered += ov
                if ov >= min(cfg.min_overlap_chars, s.end - s.start):
                    hit = True
            if hit:
                rel.append(c.chunk_id)
                best = max(best, covered / total)
        if not rel:
            q.excluded.append((g.evidence_id, "no_overlapping_chunk"))
            continue
        q.evidence.append(
            EvidenceQrel(g.evidence_id, g.filing_id, g.mapping_status.value, rel, round(best, 4))
        )
    return out


def qrels_report(qrels: dict[str, QueryQrels]) -> dict[str, object]:
    reasons = Counter(r for q in qrels.values() for _, r in q.excluded)
    refs = [r for q in qrels.values() for r in q.references]
    failures = Counter(r.failure_reason for r in refs if not r.mapped)
    n_failed = sum(failures.values())
    return {
        "n_queries": len(qrels),
        "n_evaluable_queries": sum(q.evaluable for q in qrels.values()),
        "n_excluded_queries": sum(not q.evaluable for q in qrels.values()),
        "n_evidence_included": sum(len(q.evidence) for q in qrels.values()),
        "n_evidence_excluded": sum(reasons.values()),
        "excluded_by_reason": dict(sorted(reasons.items())),
        "references": {
            "n_references": len(refs),
            "n_mapped": len(refs) - n_failed,
            "n_unmapped": n_failed,
            "mapping_failure_rate": n_failed / len(refs) if refs else None,
            "mapping_failures_by_reason": dict(sorted(failures.items())),
            "coverage_basis": dict(sorted(Counter(r.basis for r in refs if r.mapped).items())),
            "n_coverage_queries": sum(q.coverage_evaluable for q in qrels.values()),
            "n_queries_without_references": sum(not q.references for q in qrels.values()),
            "n_queries_all_unmapped": sum(
                bool(q.references) and not any(r.mapped for r in q.references)
                for q in qrels.values()
            ),
        },
    }