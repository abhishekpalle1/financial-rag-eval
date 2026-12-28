from __future__ import annotations

from finder_lab.chunking.base import Chunker
from finder_lab.chunking.fixed import FixedTokenChunker
from finder_lab.chunking.layout_hybrid import LayoutHybridChunker
from finder_lab.config import ChunkingConfig
from finder_lab.utils.tokenization import get_tokenizer


def get_chunker(cfg: ChunkingConfig) -> Chunker:
    tokenizer = get_tokenizer(cfg.tokenizer)
    if cfg.strategy == "fixed":
        return FixedTokenChunker(cfg.fixed.size, cfg.fixed.overlap, tokenizer, cfg.enrich_header)
    return LayoutHybridChunker(cfg.layout, tokenizer, cfg.enrich_header)