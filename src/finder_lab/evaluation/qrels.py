"""Chunk-level qrels from span-mapped gold evidence.

A chunk is relevant to an evidence item when it comes from the evidence's filing and overlaps one
of its source spans by at least ``min(min_overlap_chars, span length)`` characters. Evidence that is
unmapped, unreviewed-fuzzy (by policy), ambiguous (by policy) or whose filing is not in the index is
excluded from metric denominators and reported with a reason.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from finder_lab.config import QrelsConfig
from finder_lab.schemas import Chunk, Gold, MappingStatus


@dataclass
class EvidenceQrel:
    evidence_id: str
    filing_id: str
    status: str
    chunk_ids: list[str]
    best_coverage: float  # max fraction of the evidence span(s) inside a single chunk


@dataclass
class QueryQrels:
    query_id: str
    evidence: list[EvidenceQrel] = field(default_factory=list)
    excluded: list[tuple[str, str]] = field(default_factory=list)  # (evidence_id, reason)

    @property
    def relevant(self) -> list[str]:
        return list(dict.fromkeys(c for e in self.evidence for c in e.chunk_ids))

    @property
    def gold_filing_ids(self) -> list[str]:
        return list(dict.fromkeys(e.filing_id for e in self.evidence))

    @property
    def evaluable(self) -> bool:
        return bool(self.evidence)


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
    gold: list[Gold], chunks: list[Chunk], cfg: QrelsConfig, query_ids: list[str] | None = None
) -> dict[str, QueryQrels]:
    by_filing: dict[str, list[Chunk]] = defaultdict(list)
    for c in chunks:
        by_filing[c.filing_id].append(c)
    out: dict[str, QueryQrels] = {}
    for qid in query_ids or []:
        out[qid] = QueryQrels(qid)
    for g in gold:
        if query_ids is not None and g.query_id not in out:
            continue
        q = out.setdefault(g.query_id, QueryQrels(g.query_id))
        reason = exclusion_reason(g, cfg)
        if reason is None and g.filing_id not in by_filing:
            reason = "filing_not_indexed"
        if reason is not None:
            q.excluded.append((g.evidence_id, reason))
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
    return {
        "n_queries": len(qrels),
        "n_evaluable_queries": sum(q.evaluable for q in qrels.values()),
        "n_excluded_queries": sum(not q.evaluable for q in qrels.values()),
        "n_evidence_included": sum(len(q.evidence) for q in qrels.values()),
        "n_evidence_excluded": sum(reasons.values()),
        "excluded_by_reason": dict(sorted(reasons.items())),
    }