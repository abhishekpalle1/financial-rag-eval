"""Build retrievers / pipelines (E1-E7, filter arms, embedding backbones) from config."""

from __future__ import annotations

from finder_lab.config import ExperimentConfig
from finder_lab.indexing.store import IndexBundle
from finder_lab.ingestion.edgar import TickerLookup
from finder_lab.llm import GeminiClient, LLMClient
from finder_lab.retrieval.base import Retriever
from finder_lab.retrieval.bm25 import BM25Retriever
from finder_lab.retrieval.dense import DenseRetriever, build_encoder
from finder_lab.retrieval.filter_extractor import (
    AliasDictionary,
    DeterministicExtractor,
    FilterExtractor,
    LLMFilterExtractor,
    TextOnlyExtractor,
)
from finder_lab.retrieval.fusion import HybridRetriever
from finder_lab.retrieval.pipeline import RetrievalPipeline
from finder_lab.retrieval.reranker import Reranker, build_reranker
from finder_lab.retrieval.splade import SparseRetriever, build_sparse_encoder
from finder_lab.schemas import FilterMode


class ConfigError(ValueError):
    pass


class ComponentCache:
    """Builds each component retriever once so the fallback hybrid reuses loaded indexes."""

    def __init__(self, cfg: ExperimentConfig, bundle: IndexBundle):
        self.cfg = cfg
        self.bundle = bundle
        self._cache: dict[str, Retriever] = {}

    def get(self, kind: str) -> Retriever:
        if kind not in self._cache:
            self._cache[kind] = self._build(kind)
        return self._cache[kind]

    def _build(self, kind: str) -> Retriever:
        cfg = self.cfg
        if kind == "bm25":
            index = self.bundle.bm25()
            p = cfg.index.bm25
            if (index.k1, index.b) != (p.k1, p.b):
                index.set_params(p.k1, p.b)
            return BM25Retriever(index, name="bm25")
        if kind == "dense":
            encoder = build_encoder(cfg.index.dense)
            return DenseRetriever(
                encoder,
                self.bundle.dense(encoder.name, cfg.index.vector_backend),
                name=f"dense:{encoder.name}",
            )
        if kind == "sparse":
            enc = build_sparse_encoder(cfg.index.sparse)
            return SparseRetriever(enc, self.bundle.sparse(enc.name), name=f"sparse:{enc.name}")
        raise ConfigError(f"Unknown retrieval component: {kind}")


def combine(components: list[Retriever], cfg: ExperimentConfig) -> Retriever:
    if len(components) == 1:
        return components[0]
    f = cfg.retrieval.fusion
    return HybridRetriever(
        components,
        method=f.method,
        rrf_k=f.rrf_k,
        weights=f.weights,
        normalization=f.normalization,
        depth=cfg.retrieval.candidate_depth,
    )


def build_alias_dictionary(cfg: ExperimentConfig, bundle: IndexBundle) -> AliasDictionary:
    pairs = {
        (c.metadata.get("ticker"), c.metadata.get("company"))
        for c in bundle.store.chunks
        if c.metadata.get("ticker")
    }
    lookup = TickerLookup.from_file(cfg.paths.resolve("company_tickers"))
    titles = {t: info.title for t, info in lookup.by_ticker.items()}
    return AliasDictionary.build(sorted(pairs, key=str), titles, cfg.paths.resolve("ticker_aliases"))


def build_filter_extractor(
    cfg: ExperimentConfig,
    bundle: IndexBundle,
    primary_llm: LLMClient | None = None,
    step_up_llm: LLMClient | None = None,
) -> FilterExtractor:
    mode = cfg.filter.mode
    if mode == FilterMode.TEXT_ONLY:
        if bundle.text_field != "text":
            raise ConfigError(
                "filter.mode=text_only is the un-prefixed control: use index.text_field=text "
                "(configs/filters/text_only.yaml)."
            )
        return TextOnlyExtractor()
    deterministic = DeterministicExtractor(build_alias_dictionary(cfg, bundle))
    if mode == FilterMode.DETERMINISTIC:
        return deterministic
    llm_cfg = cfg.filter.llm
    if llm_cfg.provider == "offline_rules" and primary_llm is None:
        return DeterministicExtractor(deterministic.aliases, source="offline_rules")
    primary = primary_llm or GeminiClient(llm_cfg.primary_model)
    step_up = step_up_llm
    if step_up is None and llm_cfg.step_up_model and primary_llm is None:
        step_up = GeminiClient(llm_cfg.step_up_model)
    return LLMFilterExtractor(primary, deterministic, step_up, llm_cfg.timeout_s)


def build_pipeline(
    cfg: ExperimentConfig,
    bundle: IndexBundle,
    extractor: FilterExtractor | None = None,
    reranker: Reranker | None = None,
    cache: ComponentCache | None = None,
) -> RetrievalPipeline:
    if bundle.text_field != cfg.index.text_field:
        raise ConfigError(
            f"Index text_field {bundle.text_field!r} != config {cfg.index.text_field!r}"
        )
    cache = cache or ComponentCache(cfg, bundle)
    first_stage = combine([cache.get(c) for c in cfg.retrieval.components], cfg)
    fb_components = [cache.get(c) for c in cfg.filter.fallback_components]
    fallback = (
        fb_components[0]
        if len(fb_components) == 1
        else HybridRetriever(fb_components, "rrf", cfg.retrieval.fusion.rrf_k,
                             depth=cfg.retrieval.candidate_depth)
    )
    rr_cfg = cfg.retrieval.reranker
    reranker = reranker if reranker is not None else build_reranker(rr_cfg)
    return RetrievalPipeline(
        store=bundle.store,
        retriever=first_stage,
        extractor=extractor or build_filter_extractor(cfg, bundle),
        filter_cfg=cfg.filter,
        fallback=fallback,
        reranker=reranker if rr_cfg.enabled or reranker is not None else None,
        rerank_depth=rr_cfg.depth,
        hydrate_neighbors=rr_cfg.hydrate_neighbors,
        text_field=bundle.text_field,
        name=f"{cfg.retrieval.rung}:{first_stage.name}",
    )