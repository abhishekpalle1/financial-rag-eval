"""Chunk store and the aligned index bundle.

All components (BM25, dense vectors per encoder, sparse postings per encoder) are built from the
same ordered chunk-ID list. The bundle manifest records that list's hash, and loading fails loudly
if the chunk manifest on disk no longer matches (prevents hybrid-fusion desynchronisation).
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from finder_lab.chunking.base import load_chunks
from finder_lab.indexing.inverted import InvertedIndex
from finder_lab.indexing.lexical import BM25Index
from finder_lab.indexing.vector import VectorIndex, load_vector_index, save_vectors
from finder_lab.schemas import Chunk
from finder_lab.utils.hashing import hash_obj
from finder_lab.utils.io import read_json, write_json


class IndexAlignmentError(RuntimeError):
    pass


def normalize_ticker(ticker: str | None) -> str | None:
    return ticker.strip().upper().replace("-", ".") if ticker else None


def slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


class ChunkStore:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.ids = [c.chunk_id for c in chunks]
        if len(frozenset(self.ids)) != len(self.ids):
            raise IndexAlignmentError("Duplicate chunk IDs in chunk manifest")
        self.pos = {cid: i for i, cid in enumerate(self.ids)}
        self.tickers = np.asarray(
            [normalize_ticker(c.metadata.get("ticker")) or "" for c in chunks], dtype=object
        )
        self.years = np.asarray(
            [c.metadata.get("filing_year") or -1 for c in chunks], dtype=np.int32
        )
        self.filing_ids = np.asarray([c.filing_id for c in chunks], dtype=object)
        self._siblings: dict[str, list[int]] = defaultdict(list)
        for i in sorted(range(len(chunks)), key=lambda i: (chunks[i].filing_id, chunks[i].start)):
            key = chunks[i].parent_id or f"filing:{chunks[i].filing_id}"
            self._siblings[key].append(i)

    def __len__(self) -> int:
        return len(self.chunks)

    def ids_hash(self) -> str:
        return hash_obj(self.ids)

    def texts(self, field: str) -> list[str]:
        return [getattr(c, field) for c in self.chunks]

    def mask_for(self, ticker: str | None, years: list[int] | None = None) -> np.ndarray:
        mask = np.ones(len(self.chunks), dtype=bool)
        if ticker:
            mask &= self.tickers == normalize_ticker(ticker)
        if years:
            mask &= np.isin(self.years, np.asarray(years, dtype=np.int32))
        return mask

    def neighbors(self, i: int, n: int) -> list[int]:
        """Up to ``n`` sibling chunks on each side sharing the same parent (context hydration)."""
        if n <= 0:
            return [i]
        c = self.chunks[i]
        sibs = self._siblings[c.parent_id or f"filing:{c.filing_id}"]
        j = sibs.index(i)
        return sibs[max(0, j - n) : j + n + 1]

    def merged_text(self, idxs: list[int], field: str = "text") -> str:
        """Join chunks in document order without repeating the characters of overlapping windows.
        For ``enriched_text`` the first chunk's contextual header is kept once."""
        out = ""
        prev: Chunk | None = None
        for j in idxs:
            c = self.chunks[j]
            body = c.text
            if (
                prev is not None
                and c.filing_id == prev.filing_id
                and prev.start <= c.start < prev.end
                and len(body) == c.end - c.start  # text is a plain source slice
            ):
                out += body[prev.end - c.start :]
            else:
                out += ("\n" if out else "") + body
            if prev is None or c.filing_id != prev.filing_id or c.end > prev.end:
                prev = c
        if field != "text" and idxs:
            first = self.chunks[idxs[0]]
            enriched = getattr(first, field)
            if enriched != first.text and enriched.endswith(first.text):
                out = enriched[: len(enriched) - len(first.text)] + out
        return out

    def hydrated_text(self, i: int, n: int, field: str = "text") -> str:
        return self.merged_text(self.neighbors(i, n), field)


class IndexBundle:
    def __init__(self, root: Path, store: ChunkStore, manifest: dict[str, Any]):
        self.root = Path(root)
        self.store = store
        self.manifest = manifest
        self._bm25: BM25Index | None = None
        self._dense: dict[str, VectorIndex] = {}
        self._sparse: dict[str, InvertedIndex] = {}

    @property
    def text_field(self) -> str:
        return self.manifest["text_field"]

    @classmethod
    def create(cls, root: str | Path, chunks_dir: str | Path, text_field: str) -> IndexBundle:
        chunks, chunk_manifest = load_chunks(chunks_dir)
        store = ChunkStore(chunks)
        root = Path(root)
        existing = root / "manifest.json"
        if existing.exists():
            manifest = read_json(existing)
            if (manifest["chunk_ids_hash"] != store.ids_hash()
                    or manifest["text_field"] != text_field
                    or manifest["chunk_manifest_hash"] != chunk_manifest["chunk_manifest_hash"]):
                raise IndexAlignmentError(
                    f"{root} was built from different chunks or text_field; use a new index name."
                )
        else:
            manifest = {
                "chunks_dir": str(chunks_dir),
                "chunk_manifest_hash": chunk_manifest["chunk_manifest_hash"],
                "corpus_hash": chunk_manifest.get("corpus_hash"),
                "chunk_ids_hash": store.ids_hash(),
                "n_chunks": len(store),
                "text_field": text_field,
                "components": {"bm25": None, "dense": {}, "sparse": {}},
            }
        bundle = cls(root, store, manifest)
        bundle._save_manifest()
        return bundle

    @classmethod
    def load(cls, root: str | Path, chunks_dir: str | Path | None = None) -> IndexBundle:
        root = Path(root)
        manifest = read_json(root / "manifest.json")
        chunks, chunk_manifest = load_chunks(chunks_dir or manifest["chunks_dir"])
        store = ChunkStore(chunks)
        if store.ids_hash() != manifest["chunk_ids_hash"]:
            raise IndexAlignmentError("Chunk IDs on disk do not match the index bundle manifest")
        if chunk_manifest["chunk_manifest_hash"] != manifest["chunk_manifest_hash"]:
            raise IndexAlignmentError("Chunk manifest hash changed since the index was built")
        return cls(root, store, manifest)

    def _save_manifest(self) -> None:
        write_json(self.root / "manifest.json", self.manifest)

    def add_bm25(self, k1: float, b: float, remove_stopwords: bool, backend: str) -> BM25Index:
        idx = BM25Index(k1, b, remove_stopwords, backend).fit(self.store.texts(self.text_field))
        idx.save(self.root / "bm25")
        self.manifest["components"]["bm25"] = {"backend": idx.backend, "k1": k1, "b": b}
        self._save_manifest()
        self._bm25 = idx
        return idx

    def add_dense(self, encoder: Any, backend: str = "auto", tok: Any = None) -> VectorIndex:
        from finder_lab.retrieval.dense import truncation_stats

        texts = self.store.texts(self.text_field)
        vectors = encoder.encode_documents(texts)
        if vectors.shape[0] != len(texts):
            raise IndexAlignmentError("Encoder returned a different number of vectors")
        key = slug(encoder.name)
        save_vectors(self.root / "dense" / key, vectors)
        meta: dict[str, Any] = {"model": encoder.name, "dim": int(vectors.shape[1])}
        if tok is not None:
            meta.update(truncation_stats(texts, encoder.max_tokens, tok))
            meta["max_tokens"] = encoder.max_tokens
        self.manifest["components"]["dense"][key] = meta
        self._save_manifest()
        self._dense[key] = load_vector_index(self.root / "dense" / key, backend)
        return self._dense[key]

    def add_sparse(self, encoder: Any) -> InvertedIndex:
        index = InvertedIndex.from_doc_weights(
            encoder.encode_documents(self.store.texts(self.text_field))
        )
        key = slug(encoder.name)
        index.save(self.root / "sparse" / key)
        self.manifest["components"]["sparse"][key] = {"model": encoder.name}
        self._save_manifest()
        self._sparse[key] = index
        return index

    def bm25(self) -> BM25Index:
        if self._bm25 is None:
            if not self.manifest["components"].get("bm25"):
                raise FileNotFoundError(f"No BM25 component in {self.root}; run `index` first")
            self._bm25 = BM25Index.load(self.root / "bm25")
        return self._bm25

    def dense(self, model_name: str, backend: str = "auto") -> VectorIndex:
        key = slug(model_name)
        if key not in self._dense:
            if key not in self.manifest["components"]["dense"]:
                raise FileNotFoundError(f"No dense index for {model_name} in {self.root}")
            self._dense[key] = load_vector_index(self.root / "dense" / key, backend)
        return self._dense[key]

    def sparse(self, model_name: str) -> InvertedIndex:
        key = slug(model_name)
        if key not in self._sparse:
            if key not in self.manifest["components"]["sparse"]:
                raise FileNotFoundError(f"No sparse index for {model_name} in {self.root}")
            self._sparse[key] = InvertedIndex.load(self.root / "sparse" / key)
        return self._sparse[key]