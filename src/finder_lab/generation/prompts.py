"""Context assembly with provenance headers and the source-only prompt with refusal formula."""

from __future__ import annotations

from dataclasses import dataclass, field

from finder_lab.indexing.store import ChunkStore
from finder_lab.llm import REFUSAL_TEXT
from finder_lab.schemas import Hit
from finder_lab.utils.tokenization import Tokenizer

SYSTEM_PROMPT = f"""You are a financial analyst answering questions strictly from numbered excerpts of SEC 10-K filings.
Rules:
1. Use ONLY the context excerpts. Never use outside knowledge or memory of the company.
2. Every factual sentence and every number must carry an inline citation such as [Ref 1] or [Ref 2, 3] that points to the excerpt(s) supporting it.
3. Do not interpolate, extrapolate or estimate values that are not stated in the excerpts. If you compute a value, state the cited inputs and the operation.
4. Keep units, periods and signs exactly as reported (e.g. "in millions", fiscal year).
5. If the excerpts are insufficient, contradictory, or lack the decisive figure, reply with exactly: "{REFUSAL_TEXT}"
"""


@dataclass
class ContextItem:
    ref_id: int
    chunk_id: str
    chunk_ids: list[str]  # primary chunk + hydrated neighbours, in document order
    filing_id: str
    ticker: str | None
    fiscal_year: int | None
    section: str | None
    text: str
    score: float
    start: int
    end: int
    meta: dict[str, object] = field(default_factory=dict)
    # Chunks whose text is fully present in ``text`` after budget trimming (None = not tracked).
    supplied_chunk_ids: list[str] | None = None

    @property
    def supplied(self) -> list[str]:
        return self.chunk_ids if self.supplied_chunk_ids is None else self.supplied_chunk_ids

    def header(self) -> str:
        return (
            f"[Ref ID: {self.ref_id} | Ticker: {self.ticker or 'NA'} | "
            f"FY: {self.fiscal_year or 'NA'} | Section: {self.section or 'NA'}]"
        )


def build_context(
    hits: list[Hit],
    store: ChunkStore,
    top_k: int,
    hydrate_neighbors: int,
    max_context_tokens: int,
    tok: Tokenizer,
) -> tuple[list[ContextItem], bool]:
    """Returns (items, truncated). Neighbours already shown are not repeated.

    ``supplied_chunk_ids`` lists the chunks whose text survives trimming in full (``merged_text``
    is append-only, so chunk m is complete iff the merge of the first m+1 chunks fits)."""
    items: list[ContextItem] = []
    used: dict[int, None] = {}
    budget = max_context_tokens
    truncated = False
    for h in hits[:top_k]:
        i = store.pos[h.chunk_id]
        if i in used:
            continue
        idxs = [j for j in store.neighbors(i, hydrate_neighbors) if j not in used]
        text = store.merged_text(idxs)
        supplied = [store.ids[j] for j in idxs]
        n = tok.count(text)
        if n > budget:
            if not items:  # always keep the top hit, trimmed to the budget
                spans = tok.offsets(text)
                if budget > 0 and len(spans) >= budget:
                    text = text[: spans[budget - 1][1]]
                    supplied = [store.ids[j] for m, j in enumerate(idxs)
                                if len(store.merged_text(idxs[: m + 1])) <= len(text)]
            truncated = True
            if items:
                break
        budget -= n
        used.update(dict.fromkeys(idxs))
        c = store.chunks[i]
        items.append(
            ContextItem(
                ref_id=len(items) + 1,
                chunk_id=c.chunk_id,
                chunk_ids=[store.ids[j] for j in idxs],
                filing_id=c.filing_id,
                ticker=c.metadata.get("ticker"),
                fiscal_year=c.metadata.get("filing_year"),
                section=c.section,
                text=text,
                score=h.score,
                start=min(store.chunks[j].start for j in idxs),
                end=max(store.chunks[j].end for j in idxs),
                meta={"company": c.metadata.get("company"), "element_type": c.element_type.value},
                supplied_chunk_ids=supplied,
            )
        )
    return items, truncated


def format_context(items: list[ContextItem]) -> str:
    return "\n\n".join(f"{it.header()}\n{it.text}" for it in items)


def build_prompt(question: str, items: list[ContextItem]) -> str:
    q = " ".join(question.split())
    return (
        f"Context:\n\n{format_context(items)}\n\n"
        f"Question: {q}\n"
        "Answer using only the context, with [Ref n] citations:"
    )


def reformulation_prompt(question: str, attempt: int) -> str:
    return (
        "Rewrite this question about a company's 10-K filing as a concise search query that names "
        "the company, the fiscal year and the specific line item or disclosure. Return only the "
        f"query.\nAttempt: {attempt}\nQuestion: {' '.join(question.split())}"
    )