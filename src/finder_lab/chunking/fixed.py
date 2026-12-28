"""Fixed-token baseline: 512-token windows with 64-token overlap, no layout awareness."""

from __future__ import annotations

from finder_lab.chunking.base import build_chunk, dominant_block
from finder_lab.schemas import Chunk, ElementType, Filing
from finder_lab.utils.tokenization import RegexTokenizer, Tokenizer


class FixedTokenChunker:
    strategy = "fixed"

    def __init__(
        self,
        size: int = 512,
        overlap: int = 64,
        tokenizer: Tokenizer | None = None,
        enrich: bool = False,
    ):
        if not 0 <= overlap < size:
            raise ValueError("overlap must be in [0, size)")
        self.size = size
        self.overlap = overlap
        self.tokenizer = tokenizer or RegexTokenizer()
        self.enrich = enrich

    def chunk_filing(self, filing: Filing) -> list[Chunk]:
        offs = self.tokenizer.offsets(filing.text)
        chunks: list[Chunk] = []
        step = self.size - self.overlap
        for i in range(0, len(offs), step):
            j = min(i + self.size, len(offs))
            start, end = offs[i][0], offs[j - 1][1]
            blk = dominant_block(filing, start, end)
            chunks.append(
                build_chunk(
                    filing,
                    self.strategy,
                    start,
                    end,
                    filing.text[start:end],
                    section=blk.section if blk else None,
                    element_type=blk.element_type if blk else ElementType.NARRATIVE,
                    parent_id=None,
                    enrich=self.enrich,
                    n_tokens=j - i,
                )
            )
            if j == len(offs):
                break
        return chunks