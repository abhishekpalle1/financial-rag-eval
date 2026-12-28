"""Layout-aware hybrid chunking.

* Tables stay atomic within ``table_max_tokens``; larger tables are split by row groups and every
  sub-chunk repeats the unit line and the Markdown header row.
* Narrative and footnote runs (consecutive blocks with the same section and element type) are cut
  into 512-1,024 token chunks with ~10-15% overlap, preferring paragraph then sentence boundaries.
* ``enriched_text`` carries the deterministic contextual header.
"""

from __future__ import annotations

from bisect import bisect_right

from finder_lab.chunking.base import build_chunk
from finder_lab.config import LayoutChunkConfig
from finder_lab.schemas import Block, Chunk, ElementType, Filing
from finder_lab.utils.tokenization import RegexTokenizer, Tokenizer

_SENTENCE_END = {".", "!", "?", ";"}


class LayoutHybridChunker:
    strategy = "layout_hybrid"

    def __init__(
        self,
        cfg: LayoutChunkConfig | None = None,
        tokenizer: Tokenizer | None = None,
        enrich: bool = True,
    ):
        self.cfg = cfg or LayoutChunkConfig()
        if not 0 < self.cfg.prose_min_tokens <= self.cfg.prose_max_tokens:
            raise ValueError("require 0 < prose_min_tokens <= prose_max_tokens")
        self.tokenizer = tokenizer or RegexTokenizer()
        self.enrich = enrich

    def chunk_filing(self, filing: Filing) -> list[Chunk]:
        chunks: list[Chunk] = []
        run: list[Block] = []
        last_table_parent: str | None = None

        def flush() -> None:
            if run:
                parent = (
                    last_table_parent
                    if run[0].element_type == ElementType.FOOTNOTE
                    else f"{filing.filing_id}#sec:{run[0].section or 'NA'}"
                )
                chunks.extend(self._prose_chunks(filing, list(run), parent))
                run.clear()

        for b in filing.blocks:
            if b.element_type == ElementType.TABLE:
                flush()
                last_table_parent = f"{filing.filing_id}#tbl{b.start}-{b.end}"
                chunks.extend(self._table_chunks(filing, b, last_table_parent))
                continue
            if run and (run[-1].section != b.section or run[-1].element_type != b.element_type):
                flush()
            run.append(b)
        flush()
        return chunks

    def _table_chunks(self, filing: Filing, b: Block, parent_id: str) -> list[Chunk]:
        n_tok = self.tokenizer.count(b.text)
        if n_tok <= self.cfg.table_max_tokens or not b.row_offsets:
            return [
                build_chunk(
                    filing, self.strategy, b.start, b.end, b.text, b.section, ElementType.TABLE,
                    parent_id, self.enrich, n_tok,
                    {"table_part": 0, "table_parts": 1, "page": b.page},
                )
            ]
        prefix = "\n".join(x for x in (b.unit_line, b.header_row) if x)
        budget = max(self.cfg.table_max_tokens - self.tokenizer.count(prefix), 1)
        groups: list[list[int]] = []
        current: list[int] = []
        current_len = 0
        for idx, span in enumerate(b.row_offsets):
            n = self.tokenizer.count(filing.text[span.start : span.end])
            if current and current_len + n > budget:
                groups.append(current)
                current, current_len = [], 0
            current.append(idx)
            current_len += n
        if current:
            groups.append(current)

        out: list[Chunk] = []
        for k, g in enumerate(groups):
            first, last = b.row_offsets[g[0]], b.row_offsets[g[-1]]
            body = filing.text[first.start : last.end]
            text = f"{prefix}\n{body}" if prefix else body
            start = b.start if k == 0 else first.start
            out.append(
                build_chunk(
                    filing, self.strategy, start, last.end, text, b.section, ElementType.TABLE,
                    parent_id, self.enrich, self.tokenizer.count(text),
                    {
                        "table_part": k,
                        "table_parts": len(groups),
                        "row_range": [g[0], g[-1]],
                        "page": b.page,
                    },
                )
            )
        return out

    def _prose_chunks(self, filing: Filing, run: list[Block], parent_id: str | None) -> list[Chunk]:
        base = run[0].start
        text = filing.text[base : run[-1].end]
        offs = [(s + base, e + base) for s, e in self.tokenizer.offsets(text)]
        if not offs:
            return []
        ends = [e for _, e in offs]
        para_bounds = sorted({bisect_right(ends, b.end) for b in run})
        sent_bounds = [
            k + 1 for k, (s, e) in enumerate(offs) if filing.text[s:e] in _SENTENCE_END
        ]
        lo_n, hi_n = self.cfg.prose_min_tokens, self.cfg.prose_max_tokens
        n = len(offs)
        out: list[Chunk] = []
        i = 0
        while i < n:
            if n - i <= hi_n:
                j = n
            else:
                lo, hi = i + lo_n, i + hi_n
                cands = [k for k in para_bounds if lo <= k <= hi]
                if not cands:
                    cands = [k for k in sent_bounds if lo <= k <= hi]
                j = max(cands) if cands else hi
            start, end = offs[i][0], offs[j - 1][1]
            out.append(
                build_chunk(
                    filing, self.strategy, start, end, filing.text[start:end], run[0].section,
                    run[0].element_type, parent_id, self.enrich, j - i,
                    {"page": run[0].page},
                )
            )
            if j >= n:
                break
            overlap = round(self.cfg.overlap_ratio * (j - i))
            nxt = max(j - overlap, i + 1)
            # never start the overlap window inside a word/number such as "3,100"
            while nxt < j and not filing.text[offs[nxt][0] - 1].isspace():
                nxt += 1
            i = nxt
        return out