"""Dense bi-encoders and the dense retriever.

``HashingEncoder`` is a deterministic offline stand-in for tests and dry runs; it is *not* a
semantic model and must never be reported as a Stage 4 result. Real backends load lazily:
Sentence Transformers (``BAAI/bge-m3``) from local files unless network is allowed, and the
Voyage / Gemini APIs only with ``FINDER_ALLOW_NETWORK=1`` plus their credentials.
"""

from __future__ import annotations

import zlib
from pathlib import Path
from typing import Protocol

import numpy as np

from finder_lab.config import EncoderConfig
from finder_lab.indexing.vector import VectorIndex
from finder_lab.utils.env import network_allowed, require_env, require_network
from finder_lab.utils.tokenization import Tokenizer, lexical_tokens


class Encoder(Protocol):
    name: str
    max_tokens: int

    def encode_documents(self, texts: list[str]) -> np.ndarray: ...

    def encode_queries(self, texts: list[str]) -> np.ndarray: ...


def _l2(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, 1e-12)).astype(np.float32)


class HashingEncoder:
    """Signed feature hashing of unigrams + bigrams (offline, deterministic)."""

    def __init__(self, dim: int = 512, max_tokens: int = 8192, name: str | None = None):
        self.dim = dim
        self.max_tokens = max_tokens
        self.name = name or f"hashing-{dim}"

    def _encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            terms = lexical_tokens(text)
            feats = terms + [f"{a} {b}" for a, b in zip(terms, terms[1:], strict=False)]
            for f in feats:
                h = zlib.crc32(f.encode("utf-8"))
                out[row, h % self.dim] += 1.0 if (h >> 31) & 1 else -1.0
        out = np.sign(out) * np.log1p(np.abs(out))
        return _l2(out)

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)


class SentenceTransformerEncoder:
    def __init__(self, cfg: EncoderConfig, device: str | None = None):
        self.cfg = cfg
        self.name = cfg.model
        self.max_tokens = cfg.max_tokens
        self.device = device
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            local_only = not network_allowed() and not Path(self.cfg.model).exists()
            self._model = SentenceTransformer(
                self.cfg.model, device=self.device, local_files_only=local_only
            )
            self._model.max_seq_length = self.cfg.max_tokens
        return self._model

    def _encode(self, texts: list[str], prefix: str) -> np.ndarray:
        model = self._load()
        vecs = model.encode(
            [prefix + t for t in texts],
            batch_size=self.cfg.batch_size,
            normalize_embeddings=self.cfg.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, self.cfg.document_prefix)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, self.cfg.query_prefix)


class VoyageEncoder:  # pragma: no cover - remote API
    CREDENTIAL_ENV = "VOYAGE_API_KEY"

    def __init__(self, cfg: EncoderConfig):
        self.cfg = cfg
        self.name = cfg.model
        self.max_tokens = cfg.max_tokens
        self._client = None

    def _embed(self, texts: list[str], input_type: str) -> np.ndarray:
        if self._client is None:
            require_network("Voyage embeddings")
            require_env(self.CREDENTIAL_ENV, "Voyage embeddings")
            import voyageai

            self._client = voyageai.Client()
        rows: list[list[float]] = []
        for i in range(0, len(texts), self.cfg.batch_size):
            batch = texts[i : i + self.cfg.batch_size]
            resp = self._client.embed(batch, model=self.cfg.model, input_type=input_type)
            rows.extend(resp.embeddings)
        return _l2(np.asarray(rows, dtype=np.float32))

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, "document")

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, "query")


class GeminiEncoder:  # pragma: no cover - remote API
    CREDENTIAL_ENV = "GEMINI_API_KEY"

    def __init__(self, cfg: EncoderConfig):
        self.cfg = cfg
        self.name = cfg.model
        self.max_tokens = cfg.max_tokens
        self._client = None

    def _embed(self, texts: list[str], task_type: str) -> np.ndarray:
        from google.genai import types

        if self._client is None:
            require_network("Gemini embeddings")
            credential = require_env(self.CREDENTIAL_ENV, "Gemini embeddings")
            from google import genai

            self._client = genai.Client(api_key=credential)
        rows: list[list[float]] = []
        for i in range(0, len(texts), self.cfg.batch_size):
            resp = self._client.models.embed_content(
                model=self.cfg.model,
                contents=texts[i : i + self.cfg.batch_size],
                config=types.EmbedContentConfig(task_type=task_type),
            )
            rows.extend(e.values for e in resp.embeddings)
        return _l2(np.asarray(rows, dtype=np.float32))

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, "RETRIEVAL_QUERY")


def build_encoder(cfg: EncoderConfig) -> Encoder:
    if cfg.kind == "hashing":
        return HashingEncoder(cfg.dim, cfg.max_tokens, cfg.model)
    if cfg.kind == "sentence_transformers":
        return SentenceTransformerEncoder(cfg)
    if cfg.kind == "voyage":
        return VoyageEncoder(cfg)
    if cfg.kind == "gemini":
        return GeminiEncoder(cfg)
    raise ValueError(f"Unknown encoder kind: {cfg.kind}")


def truncation_stats(texts: list[str], max_tokens: int, tokenizer: Tokenizer) -> dict[str, float]:
    """Share of inputs longer than the encoder context (approximate with offline tokenizers)."""
    n_over = sum(1 for t in texts if tokenizer.count(t) > max_tokens)
    return {"n_truncated": n_over, "truncation_rate": n_over / len(texts) if texts else 0.0}


class DenseRetriever:
    def __init__(self, encoder: Encoder, index: VectorIndex, name: str = "dense"):
        self.encoder = encoder
        self.index = index
        self.name = name

    def search(self, query: str, k: int, mask: np.ndarray | None = None) -> list[tuple[int, float]]:
        q = self.encoder.encode_queries([query])[0]
        return self.index.search(q, k, mask)