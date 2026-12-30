"""Versioned YAML experiment configuration.

A config file may declare ``extends: <relative path>`` (or a list of paths); parents are merged
first (deep merge, child wins). Relative ``paths.*`` entries resolve against ``paths.root``
(default: the current working directory).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from finder_lab.schemas import FilterMode
from finder_lab.utils.hashing import hash_obj


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PathsConfig(_Cfg):
    root: str = "."
    raw_qa: str = "data/raw/finder_qa.jsonl"
    raw_zip: str = "data/raw/10-k.zip"
    company_tickers: str | None = "data/raw/company_tickers.json"
    submissions_dir: str | None = "data/raw/submissions"
    ticker_aliases: str | None = "configs/resources/ticker_aliases.yaml"
    processed_dir: str = "data/processed"
    chunks_dir: str = "artifacts/chunks"
    index_dir: str = "artifacts/indexes"
    runs_dir: str = "artifacts/runs"
    results_dir: str = "results"
    cache_dir: str = "artifacts/cache"

    def resolve(self, name: str) -> Path | None:
        value = getattr(self, name)
        if value is None:
            return None
        p = Path(value)
        return p if p.is_absolute() else Path(self.root) / p


class DatasetConfig(_Cfg):
    hf_repo: str = "Linq-AI-Research/FinDER"
    revision: str | None = None  # pin a commit SHA before downloading
    split: str = "train"
    archive_filename: str = "10-k.zip"
    # Regex applied to each ZIP member path; named groups ``ticker``/``year``/``cik`` are used.
    member_pattern: str = r"(?P<ticker>[A-Za-z.\-]{1,6})[_\-\s]+(?:10-?K[_\-\s]*)?(?P<year>(?:19|20)\d{2})"
    member_suffixes: list[str] = Field(default_factory=lambda: [".htm", ".html", ".txt", ".md"])
    slice_field: str = "reasoning"  # True -> quantitative slice


class MappingConfig(_Cfg):
    shingle_size: int = 8
    candidate_filings: int = 3
    min_anchor_chars: int = 40
    fuzzy_min_coverage: float = 0.6
    fuzzy_max_span_ratio: float = 1.6
    audit_sample_per_category: int = 5


class SplitConfig(_Cfg):
    seed: int = 42
    dev_fraction: float = 0.7


class FixedChunkConfig(_Cfg):
    size: int = 512
    overlap: int = 64


class LayoutChunkConfig(_Cfg):
    prose_min_tokens: int = 512
    prose_max_tokens: int = 1024
    overlap_ratio: float = 0.12
    table_max_tokens: int = 2048


class ChunkingConfig(_Cfg):
    strategy: Literal["fixed", "layout_hybrid"] = "layout_hybrid"
    tokenizer: str = "regex"
    enrich_header: bool = True
    fixed: FixedChunkConfig = Field(default_factory=FixedChunkConfig)
    layout: LayoutChunkConfig = Field(default_factory=LayoutChunkConfig)
    max_filings: int | None = None  # deterministic dev slice for Stage 1


class BM25Config(_Cfg):
    backend: Literal["auto", "numpy", "bm25s"] = "auto"
    k1: float = 1.5
    b: float = 0.75
    remove_stopwords: bool = True


class EncoderConfig(_Cfg):
    kind: Literal["hashing", "sentence_transformers", "voyage", "gemini"] = "hashing"
    model: str = "hashing-512"
    dim: int = 512
    batch_size: int = 32
    max_tokens: int = 8192
    query_prefix: str = ""
    document_prefix: str = ""
    normalize: bool = True


class SparseEncoderConfig(_Cfg):
    kind: Literal["lexical_tf", "splade", "bge_m3_sparse"] = "lexical_tf"
    model: str = "lexical-tf"
    batch_size: int = 16
    max_tokens: int = 512


class IndexConfig(_Cfg):
    name: str | None = None  # default: "<chunk strategy>__<text_field>"
    text_field: Literal["enriched_text", "text"] = "enriched_text"
    vector_backend: Literal["auto", "numpy", "faiss"] = "auto"
    build: list[Literal["bm25", "dense", "sparse"]] = Field(
        default_factory=lambda: ["bm25", "dense"]
    )
    bm25: BM25Config = Field(default_factory=BM25Config)
    dense: EncoderConfig = Field(default_factory=EncoderConfig)
    sparse: SparseEncoderConfig = Field(default_factory=SparseEncoderConfig)


class FusionConfig(_Cfg):
    method: Literal["rrf", "linear"] = "rrf"
    rrf_k: int = 60
    weights: list[float] | None = None
    normalization: Literal["minmax", "zscore", "none"] = "minmax"


class RerankerConfig(_Cfg):
    enabled: bool = False
    kind: Literal["cross_encoder", "token_overlap"] = "cross_encoder"
    model: str = "BAAI/bge-reranker-v2-m3"
    depth: int = 50
    batch_size: int = 16
    hydrate_neighbors: int = 0  # 0 disables context hydration for reranker input


class TuningConfig(_Cfg):
    k1_grid: list[float] = Field(default_factory=lambda: [0.9, 1.2, 1.5, 1.8])
    b_grid: list[float] = Field(default_factory=lambda: [0.4, 0.6, 0.75, 0.9])
    alpha_grid: list[float] = Field(default_factory=lambda: [0.2, 0.35, 0.5, 0.65, 0.8])
    objective: str = "ndcg@10"


class RetrievalConfig(_Cfg):
    rung: str = "E3"
    components: list[Literal["bm25", "dense", "sparse"]] = Field(
        default_factory=lambda: ["bm25", "dense"]
    )
    candidate_depth: int = 100
    fusion: FusionConfig = Field(default_factory=FusionConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    tuning: TuningConfig | None = None


class LLMFilterConfig(_Cfg):
    provider: Literal["gemini", "offline_rules"] = "gemini"
    primary_model: str = "gemini-3.1-flash-lite"
    step_up_model: str | None = "gemini-3.5-flash-lite"
    timeout_s: float = 10.0


class FilterConfig(_Cfg):
    mode: FilterMode = FilterMode.DETERMINISTIC
    hard_filter_min_confidence: Literal["high", "medium"] = "high"
    apply_year_filter: bool = True
    # A 10-K for FY N also reports N-1/N-2; >0 widens the hard year filter to [min, max + tol].
    year_tolerance: int = 0
    soft_boost: float = 0.05
    fallback_components: list[Literal["bm25", "dense", "sparse"]] = Field(
        default_factory=lambda: ["bm25", "dense"]
    )
    llm: LLMFilterConfig = Field(default_factory=LLMFilterConfig)


class QrelsConfig(_Cfg):
    fuzzy_policy: Literal["include", "exclude", "reviewed_only"] = "reviewed_only"
    include_ambiguous: bool = False
    min_overlap_chars: int = 20
    chunking_miss_threshold: float = 0.5


class EvaluationConfig(_Cfg):
    split: Literal["dev", "test"] = "dev"
    k_values: list[int] = Field(default_factory=lambda: [5, 10, 20, 50])
    max_queries: int | None = None
    subset_seed: int = 42
    # Proportional sampling within dataset.slice_field strata (only used with max_queries).
    stratify: bool = False
    qrels: QrelsConfig = Field(default_factory=QrelsConfig)
    significance_anchor: str | None = None
    n_permutations: int = 10000


class LLMConfig(_Cfg):
    provider: Literal["gemini", "offline_extractive"] = "gemini"
    model: str = "gemini-3.5-flash"
    temperature: float = 0.0
    timeout_s: float = 30.0
    max_output_tokens: int = 1024


class NumericCheckConfig(_Cfg):
    # Runtime grounding check behind the API confidence score (not an evaluation metric).
    rel_tol: float = 0.01


class JudgeConfig(_Cfg):
    """One shared LLM-judge call per generated answer -> Answer Correctness + Faithfulness."""

    enabled: bool = False
    provider: Literal["gemini", "offline_mock"] = "gemini"
    model: str | None = None  # must be set explicitly when enabled; no library default
    temperature: float = 0.0
    timeout_s: float = 60.0
    max_output_tokens: int = 2048
    # judge-v2: reference-unverifiable claims no longer fail correctness (see judge.py).
    prompt_version: Literal["judge-v2"] = "judge-v2"
    cache: bool = True

    @model_validator(mode="after")
    def _explicit_model(self) -> JudgeConfig:
        if self.enabled and not self.model:
            raise ValueError(
                "generation.judge.model must be set explicitly when the judge is enabled")
        return self


class ModelPrice(_Cfg):
    input_per_1m_tokens: float
    output_per_1m_tokens: float
    # Billed thinking tokens (Gemini thoughts_token_count, reported apart from output tokens);
    # required if any occur, otherwise cost is unknown.
    thinking_per_1m_tokens: float | None = None
    # Any other reported billable tokens (e.g. tool-use prompt tokens); required if any occur.
    other_per_1m_tokens: float | None = None


class PricingConfig(_Cfg):
    """Per-model token prices. Empty by default: cost is reported as unknown, never as zero."""

    currency: str = "USD"
    basis: Literal["per_1m_tokens"] = "per_1m_tokens"
    source: str | None = None  # where/when the rates were taken from
    models: dict[str, ModelPrice] = Field(default_factory=dict)


class GenerationConfig(_Cfg):
    top_k: int = 5
    hydrate_neighbors: int = 1
    max_context_tokens: int = 6000
    min_evidence_score: float = 0.0
    # Workflow sufficiency: share of query content terms present in the top-k context.
    min_term_coverage: float = 0.5
    require_citations: bool = True
    max_reformulations: int = 2
    workflow: Literal["single_pass", "bounded"] = "single_pass"
    llm: LLMConfig = Field(default_factory=LLMConfig)
    numeric: NumericCheckConfig = Field(default_factory=NumericCheckConfig)
    # Phase 2 evaluation only (the API never caches): reuse generations keyed by exact prompt.
    cache: bool = True
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    pricing: PricingConfig = Field(default_factory=PricingConfig)


class ExperimentConfig(_Cfg):
    run_name: str = "experiment"
    phase: Literal[1, 2] = 1
    frozen: bool = False
    paths: PathsConfig = Field(default_factory=PathsConfig)
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    mapping: MappingConfig = Field(default_factory=MappingConfig)
    split: SplitConfig = Field(default_factory=SplitConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    index: IndexConfig = Field(default_factory=IndexConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    filter: FilterConfig = Field(default_factory=FilterConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    source_path: str | None = Field(default=None, exclude=True)

    @model_validator(mode="after")
    def _default_index_name(self) -> ExperimentConfig:
        if self.index.name is None:
            self.index.name = f"{self.chunking.strategy}__{self.index.text_field}"
        return self

    def config_hash(self) -> str:
        data = self.model_dump(mode="json", exclude={"source_path", "run_name"})
        data["paths"] = {}  # paths are machine-specific, not part of the experiment identity
        return hash_obj(data)


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _load_raw(path: Path, seen: set[Path]) -> dict[str, Any]:
    path = path.resolve()
    if path in seen:
        raise ValueError(f"Circular 'extends' detected at {path}")
    seen = seen | {path}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parents = data.pop("extends", None)
    if parents is None:
        return data
    if isinstance(parents, str):
        parents = [parents]
    merged: dict[str, Any] = {}
    for parent in parents:
        merged = deep_merge(merged, _load_raw(path.parent / parent, seen))
    return deep_merge(merged, data)


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> ExperimentConfig:
    raw = _load_raw(Path(path), set())
    if overrides:
        raw = deep_merge(raw, overrides)
    cfg = ExperimentConfig.model_validate(raw)
    cfg.source_path = str(path)
    return cfg


def parse_override(expr: str) -> dict[str, Any]:
    """``"retrieval.fusion.rrf_k=30"`` -> ``{"retrieval": {"fusion": {"rrf_k": 30}}}``."""
    key, sep, value = expr.partition("=")
    if not key or not sep:
        raise ValueError(f"Override must look like key.path=value, got {expr!r}")
    parsed = yaml.safe_load(value)
    out: dict[str, Any] = {}
    cursor = out
    parts = key.split(".")
    for part in parts[:-1]:
        cursor = cursor.setdefault(part, {})
    cursor[parts[-1]] = parsed
    return out