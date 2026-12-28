"""Learned-sparse retrieval (SPLADE / bge-m3 lexical weights) over an ``InvertedIndex``.

``LexicalTfSparseEncoder`` is an offline stand-in (log-TF plus a small financial acronym
expansion table) used by tests and dry runs; it is not SPLADE and must not be reported as E4.
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Protocol

import numpy as np

from finder_lab.config import SparseEncoderConfig
from finder_lab.indexing.inverted import InvertedIndex, top_k
from finder_lab.utils.env import network_allowed
from finder_lab.utils.tokenization import lexical_tokens

FINANCE_EXPANSIONS: dict[str, list[str]] = {
    "rev": ["revenue", "revenues"],
    "revs": ["revenue", "revenues"],
    "eps": ["earnings", "share"],
    "yoy": ["year", "increase", "decrease"],
    "opex": ["operating", "expenses"],
    "capex": ["capital", "expenditures"],
    "fcf": ["free", "cash", "flow"],
    "ebitda": ["earnings", "depreciation", "amortization"],
    "mgmt": ["management"],
    "sga": ["selling", "general", "administrative"],
    "cogs": ["cost", "goods", "sold"],
    "roe": ["return", "equity"],
    "roa": ["return", "assets"],
    "d&a": ["depreciation", "amortization"],
    "r&d": ["research", "development"],
    "hc": ["employees", "headcount"],
    "div": ["dividend", "dividends"],
    "buyback": ["repurchase", "repurchases"],
    "lt": ["long", "term"],
}


class SparseEncoder(Protocol):
    name: str

    def encode_documents(self, texts: list[str]) -> list[dict[str, float]]: ...

    def encode_queries(self, texts: list[str]) -> list[dict[str, float]]: ...


class LexicalTfSparseEncoder:
    def __init__(self, name: str = "lexical-tf", expansion_weight: float = 0.5):
        self.name = name
        self.expansion_weight = expansion_weight

    @staticmethod
    def _tf(text: str) -> dict[str, float]:
        return {t: 1.0 + math.log(c) for t, c in Counter(lexical_tokens(text)).items()}

    def encode_documents(self, texts: list[str]) -> list[dict[str, float]]:
        return [self._tf(t) for t in texts]

    def encode_queries(self, texts: list[str]) -> list[dict[str, float]]:
        out = []
        for text in texts:
            weights = self._tf(text)
            for term in list(weights):
                for exp in FINANCE_EXPANSIONS.get(term, []):
                    weights[exp] = max(weights.get(exp, 0.0), self.expansion_weight)
            out.append(weights)
        return out


class SpladeEncoder:  # pragma: no cover - requires torch + model weights
    def __init__(self, cfg: SparseEncoderConfig, device: str | None = None):
        self.cfg = cfg
        self.name = cfg.model
        self.device = device
        self._tok = None
        self._model = None

    def _load(self) -> None:
        if self._model is None:
            from transformers import AutoModelForMaskedLM, AutoTokenizer

            local_only = not network_allowed() and not Path(self.cfg.model).exists()
            self._tok = AutoTokenizer.from_pretrained(self.cfg.model, local_files_only=local_only)
            self._model = AutoModelForMaskedLM.from_pretrained(
                self.cfg.model, local_files_only=local_only
            )
            self._model.eval()
            if self.device:
                self._model.to(self.device)

    def _encode(self, texts: list[str]) -> list[dict[str, float]]:
        import torch

        self._load()
        out: list[dict[str, float]] = []
        for i in range(0, len(texts), self.cfg.batch_size):
            batch = self._tok(
                texts[i : i + self.cfg.batch_size],
                padding=True,
                truncation=True,
                max_length=self.cfg.max_tokens,
                return_tensors="pt",
            )
            if self.device:
                batch = {k: v.to(self.device) for k, v in batch.items()}
            with torch.no_grad():
                logits = self._model(**batch).logits
            weights = torch.log1p(torch.relu(logits)) * batch["attention_mask"].unsqueeze(-1)
            pooled = weights.max(dim=1).values.cpu().numpy()
            for row in pooled:
                ids = np.flatnonzero(row)
                terms = self._tok.convert_ids_to_tokens(ids.tolist())
                out.append({t: float(row[j]) for t, j in zip(terms, ids, strict=True)})
        return out

    def encode_documents(self, texts: list[str]) -> list[dict[str, float]]:
        return self._encode(texts)

    def encode_queries(self, texts: list[str]) -> list[dict[str, float]]:
        return self._encode(texts)


class BgeM3SparseEncoder:  # pragma: no cover - requires FlagEmbedding + model weights
    """bge-m3 native lexical weights (dense + native sparse arm of Stage 4)."""

    def __init__(self, cfg: SparseEncoderConfig):
        self.cfg = cfg
        self.name = f"{cfg.model}:sparse"
        self._model = None

    def _encode(self, texts: list[str]) -> list[dict[str, float]]:
        if self._model is None:
            from FlagEmbedding import BGEM3FlagModel

            self._model = BGEM3FlagModel(self.cfg.model, use_fp16=False)
        res = self._model.encode(
            texts,
            batch_size=self.cfg.batch_size,
            max_length=self.cfg.max_tokens,
            return_dense=False,
            return_sparse=True,
        )
        return [{str(k): float(v) for k, v in w.items()} for w in res["lexical_weights"]]

    def encode_documents(self, texts: list[str]) -> list[dict[str, float]]:
        return self._encode(texts)

    def encode_queries(self, texts: list[str]) -> list[dict[str, float]]:
        return self._encode(texts)


def build_sparse_encoder(cfg: SparseEncoderConfig) -> SparseEncoder:
    if cfg.kind == "lexical_tf":
        return LexicalTfSparseEncoder(cfg.model)
    if cfg.kind == "splade":
        return SpladeEncoder(cfg)
    if cfg.kind == "bge_m3_sparse":
        return BgeM3SparseEncoder(cfg)
    raise ValueError(f"Unknown sparse encoder kind: {cfg.kind}")


class SparseRetriever:
    def __init__(self, encoder: SparseEncoder, index: InvertedIndex, name: str = "sparse"):
        self.encoder = encoder
        self.index = index
        self.name = name

    def search(self, query: str, k: int, mask: np.ndarray | None = None) -> list[tuple[int, float]]:
        q = self.encoder.encode_queries([query])[0]
        return top_k(self.index.score(q), k, mask)