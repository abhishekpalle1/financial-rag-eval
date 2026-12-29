# finder-rag

Reproducible financial retrieval and grounded generation on [FinDER](https://huggingface.co/datasets/Linq-AI-Research/FinDER) (arXiv:2504.15800); spec: [docs/FinDER_Retrieval_Spec.md](docs/FinDER_Retrieval_Spec.md).
- **Phase 1** researches retrieval: chunking, the E1–E7 ladder, filters and embeddings, with no LLM answers.
- **Phase 2** serves cited answers from the frozen retriever through FastAPI.

> **Status: no experiment has been run.** `results/` has no numbers. Cite only runs whose `summary.json` has `"reportable": true`.

## AI Engineering Highlights

- **Leak-free splits.** A grouped, deduplicated ~70/30 `dev`/`test` split that can't be overwritten (`split_hash`). All tuning uses `dev`. `tune`/`evaluate --split test` exit 2 (`LeakageError`) unless the config sets `frozen: true`.
- **Provenance-gated reporting.** Runs record `config_hash`, `corpus_hash`, `split_hash`, model revisions, hardware and the `metric_schema` version. Offline stand-ins or an unpinned or mismatched `dataset.revision` force `"reportable": false`. `compare`/`report` refuse runs from an older metric schema.
- **Paired statistics.** Sign-flip permutation tests (10,000 permutations) and bootstrap 95% CIs against E3, plus fixed/regressed query diffs, for each of the qualitative and quantitative slices.
- **Failure taxonomy.** One deterministic tag per failed query: `MAPPING_ERROR` → `FILTER_CLIFF` → `CHUNKING_MISS` → `RETRIEVAL_MISS` → `RERANKER_DROP` → `CONTEXT_TRUNCATION` → `GENERATION_FAITHFULNESS` → `NUMERIC_REASONING_FAIL` → `ABSTENTION_ERROR`. Unmapped and ambiguous gold is reported explicitly: kept out of chunk-level metrics, counted with zero coverage in PartialCov/Cov/AllEv, never silently scored as irrelevant.
- **Grounded generation.** Required `[Ref n]` citations and numbers checked against the cited context (±1%). Weak evidence or an LLM timeout leads to abstention, never a 500. At most 2 reformulations.

## Quickstart

```bash
uv venv                                   # .venv/ (ignored by Git); Python 3.11+
uv sync --extra dev --extra api           # tests, dry-runs, offline smoke flow
uv run python -m pytest                   # offline unit, integration and CLI end-to-end tests
uv run finder-lab --help
uv run ruff check src tests               # line length 100
uv sync --extra dev --extra api --extra data --extra retrieval --extra llm   # real backends (or --all-extras)
```

**Smoke flow.** [configs/smoke/fixture.yaml](configs/smoke/fixture.yaml) runs on `artifacts/smoke/raw/` (see [tests/fixtures/](tests/fixtures)) with deterministic offline stand-ins for the encoder, reranker, filter and LLM. Smoke runs are never reportable.

## CLI

`uv run finder-lab <command> --config <yaml> [-o key.path=value ...] [--dry-run]`. Configs chain with `extends:`; `--dry-run` prints the resolved plan with no side effects.

Commands: `download`, `inspect-data`, `prepare`, `split`, `chunk`, `index`, `tune`, `evaluate` (`--phase 1|2`, `--split dev|test`), `compare`, `report` (`--table ladder|filters|embeddings|chunking`), `serve` (`GET /health`, `POST /query`). `compare` and `report` exit 2 (`MetricSchemaError`) on runs not computed under the current metric schema (v2) unless given `--allow-metric-schema-mismatch`.

**Where outputs go:** `artifacts/runs/<run_id>/` (`summary.json`, `run.json`, `config.json`, `per_query.jsonl`, `failures.jsonl`, `failure_audit_sample.jsonl`) plus `results/<run_id>.md`, where `<run_id>` = `<UTC timestamp>_<run_name slug>_<config_hash[:8]>`. Chunks go to `artifacts/chunks/<strategy>/`; indexes to `artifacts/indexes/<strategy>/<strategy>__<text_field>/` (`chunking.max_filings: N` appends `__first<N>`).

## Experiment Plan

Stages 0–4 use `dev` only; `test` is used only after `frozen: true`. `<E3>` and similar placeholders stand for a `run_id`.

| Stage | Purpose | Key command(s) | Primary artifact & gate |
|---|---|---|---|
| **Phase 1 — Retrieval** | | | |
| 0 Data prep | Pinned FinDER + `10-k.zip` → parsed corpus with mapped evidence → grouped ~70/30 split (seed 42) | `download` → `inspect-data` → `prepare` → `split` | Primary: `data/processed/filings.jsonl`, `queries.jsonl`, `answers.jsonl`, `gold.jsonl`, `splits.json`. Audit: `data/raw/`, `corpus_manifest.json`, `mapping_report.json`. |
| 1 Chunking | `layout_hybrid` vs `fixed_512`. Both inherit E3 retrieval (untuned BM25 + dense, RRF, no reranker) from [configs/base.yaml](configs/base.yaml). | `chunk` → `index` → `evaluate` → `report --table chunking` + `compare` | Pick on PartialCov/Cov/AllEv@5–50 ([Stage 1](#stage-1-chunking-comparison-dev)). Same `corpus_hash` and `split_hash`. |
| 2&nbsp;Retriever comparison | E1–E7: BM25, dense, SPLADE, hybrids (RRF, tuned), + reranker; `deterministic` filter | `tune` (E5) → `evaluate` ×7 → `compare` vs E3 | `results/table1_ladder.md`. All runs reportable. |
| 3 Filters | `text_only` / `deterministic` / `llm_primary` | `evaluate` ×3 | `results/table2_filters.md`. Check Recall-Cliff %; if the ranking reverses, check E3/E5 parity. |
| 4&nbsp;Embeddings | bge-m3 ×2, `gemini-embedding-2`, `voyage-4-large` | `index` + `evaluate` ×4 | `results/table3_embeddings.md`. Check Truncation %. |
| 5 Freeze & test | Final Phase 1 number | `evaluate --split test` | One reportable `test` run. No edits afterwards. |
| **Phase 2 — Generation** | | | |
| 6 Generate & serve | Answer quality and the API | `evaluate --phase 2`, `serve`, [Docker](#container-phase-2) | Reportable `dev`/`test` runs (never `offline_extractive`). `POST /query` cites or abstains. |

**Stage 0 data files** (`data/processed/`):

| File | Role | Used by |
|---|---|---|
| `filings.jsonl` | Corpus: parsed 10-K filings extracted from `10-k.zip` | `chunk`, `index`, and linking `gold.jsonl` references to filing spans |
| `queries.jsonl` | The questions being evaluated | Retrieval and generation |
| `gold.jsonl` | Retrieval ground truth: the filing and source spans each reference maps to | Chunk-level qrels; span-based reference coverage; citation precision and recall |
| `answers.jsonl` | Generation ground truth: the expected final answer, kept apart from queries | Phase 2 only (numeric pass rate, RAGAS) |

Unmapped `gold.jsonl` references have no span in `filings.jsonl`, so no local retriever can find them.
- **Chunk-level metrics** (Recall, Precision, nDCG, MRR, Hit, MAP) leave them out of the denominators and report them in `excluded_by_reason`.
- **Reference coverage** (PartialCov, Cov, AllEv) keeps them in the denominator with zero coverage, and reports them in `qrels.references` (`n_unmapped`, `mapping_failure_rate`).
- Check `n_excluded_queries` and `mapping_failure_rate` alongside recall.

**Config edits:**
- **Stage 2:** Copy `tuning.json` `overrides` (`index.bm25.k1`, `index.bm25.b`, fusion weights) into `e5_tuned.yaml`, and point `e7_reranked.yaml` at the best of E1–E6.
- **Unexpected winners:** propagate them through `base.yaml` (`chunking`, `index.text_field`), the `extends:` of `configs/filters/*`, or `-o filter.mode=<mode>` on `configs/embeddings/*`.
- **Freeze:** set the winners and `frozen: true` in [configs/phase1_frozen.yaml](configs/phase1_frozen.yaml).
- **Phase 2:** [rag_baseline.yaml](configs/generation/rag_baseline.yaml) has `workflow: single_pass|bounded` and `ragas_enabled`.

```bash
# Stage 0: prep (download needs network; see credentials below)
FINDER_ALLOW_NETWORK=1 uv run finder-lab download --config configs/base.yaml   # refuses unpinned dataset.revision; --allow-unpinned => non-reportable
uv run finder-lab inspect-data --config configs/base.yaml   # n_with_ticker/n_with_year confirm member_pattern; no duplicate IDs; checksums after prepare
uv run finder-lab prepare      --config configs/base.yaml   # --limit-filings N for a subset; also writes mapping_audit_sample.jsonl
uv run finder-lab split        --config configs/base.yaml   # writes splits.json; immutable without --force

# Stage 1: chunking (dev)
for c in layout_hybrid fixed_512; do
  uv run finder-lab chunk    --config configs/chunking/$c.yaml
  uv run finder-lab index    --config configs/chunking/$c.yaml
  uv run finder-lab evaluate --config configs/chunking/$c.yaml --split dev
done
uv run finder-lab report --table chunking --runs artifacts/runs/<fixed_512> artifacts/runs/<layout_hybrid> --out results/stage1_chunking.md
uv run finder-lab compare --a artifacts/runs/<fixed_512> --b artifacts/runs/<layout_hybrid> \
  --metrics partialcov@5 partialcov@10 partialcov@20 partialcov@50 cov@5 cov@10 cov@20 cov@50 \
            allev@5 allev@10 allev@20 allev@50 recall@10 precision@10 ndcg@10 mrr@10 hit@10

# Stage 2: retriever comparison, E1–E7 (dev)
uv run finder-lab index --config configs/retrieval/e6_splade_dense.yaml   # adds SPLADE to the shared index
uv run finder-lab tune  --config configs/retrieval/e5_tuned.yaml --split dev
for c in e1_bm25 e2_dense e3_hybrid_rrf e4_splade e5_tuned e6_splade_dense e7_reranked; do
  uv run finder-lab evaluate --config configs/retrieval/$c.yaml --split dev
done
uv run finder-lab compare --a artifacts/runs/<E3> --b artifacts/runs/<E5>   # repeat for each rung vs E3

# Stage 3: filter ablation (dev)
uv run finder-lab index --config configs/filters/text_only.yaml            # builds the <strategy>__text index
for c in text_only deterministic llm_primary; do
  uv run finder-lab evaluate --config configs/filters/$c.yaml --split dev
done

# Stage 4: embeddings (dev)
for c in bge_m3_dense bge_m3_dense_sparse gemini_embedding_2 voyage_4_large; do
  uv run finder-lab index    --config configs/embeddings/$c.yaml
  uv run finder-lab evaluate --config configs/embeddings/$c.yaml --split dev
done

# Stage 5: freeze & test
uv run finder-lab evaluate --config configs/phase1_frozen.yaml --split test

# Stage 6: Phase 2
uv run finder-lab evaluate --config configs/generation/rag_baseline.yaml --phase 2 --split dev
uv run finder-lab evaluate --config configs/generation/rag_baseline.yaml --phase 2 --split test   # needs frozen: true
uv run finder-lab serve    --config configs/generation/rag_baseline.yaml --port 8000
```

## Metrics & Definitions

Every metric is implemented in [src/finder_lab/](src/finder_lab) or named in the spec.
- Chunk-level relevance is binary. R = chunks overlapping evaluable gold spans by ≥ `min_overlap_chars` (20).
- Reference coverage (PartialCov/Cov/AllEv) is span-based. See [docs/Retrieval Metrics.md](docs/Retrieval%20Metrics.md#7-how-finder-lab-computes-span-coverage).
- Scores are per-query means for k ∈ {5, 10, 20, 50}, on the `all`, `qualitative` and `quantitative` slices.
- Each metric is averaged over the queries that define it.
  - Chunk metrics need chunk-level labels.
  - Coverage metrics need at least one gold reference.

**Retrieval (Phase 1)**

| Metric | Definition / Formula | Better | Notes |
|---|---|---|---|
| Recall@k | (relevant chunks in top k) / R | ↑ | Depends on chunk size. |
| Precision@k | (relevant chunks in top k) / k | ↑ | k ≤ 20 |
| nDCG@k | Binary-gain DCG@k / ideal DCG over min(R, k) | ↑ | k ≤ 10; `ndcg@10` is the E5 tuning objective. |
| MRR@10 | 1 / rank of the first relevant chunk in the top 10 | ↑ | |
| Hit@k | 1 if any relevant chunk is in the top k | ↑ | |
| MAP@k | Σ Precision@i · rel(i) for i ≤ k, / min(R, k) | ↑ | |
| PartialCov@k | Mean over references of coverage(R) = \|∪ (top-k chunk spans ∩ R)\| / \|R\| | ↑ | Span union, so overlaps and redundant chunks add nothing. Metric schema v2. |
| Cov@k | (references with coverage(R) = 1) / references | ↑ | Strict: 100% of the reference text. Always ≤ PartialCov@k. v1 used reference-hit. |
| AllEv@k | 1 if every reference has coverage(R) = 1 | ↑ | `allev@10 < 1` marks a failure. |

**Statistical & diagnostics**

| Metric | Definition / Formula | Better | Notes |
|---|---|---|---|
| Δ (delta) | mean(B) − mean(A) over paired queries | sign | `compare` reports `mean_a`, `mean_b`, `n_paired`. |
| Permutation p-value | Two-sided sign-flip: (count of \|Δ\*\| ≥ \|Δ\| + 1) / (permutations + 1) | ↓ | `--permutations 10000` |
| 95% CI | Bootstrap percentile interval of the mean paired Δ | excludes 0 | |
| Fixed / regressed / persistent misses | `allev@10` pass or fail in A versus B | more fixed | `compare` diff |
| Failure tags | One tag per failed query, by the precedence above | ↓ | `CHUNKING_MISS`: best chunk coverage < 0.5. |
| Qrels coverage | `n_evaluable_queries`, `n_excluded_queries`, `n_evidence_excluded`, `excluded_by_reason` | ↓ excluded | Reasons: unmapped, unreviewed-fuzzy, ambiguous, `zero_length`, `filing_not_indexed`, `no_overlapping_chunk`. |
| Reference mapping | `qrels.references`: `n_references`, `n_mapped`, `n_unmapped`, `mapping_failure_rate`, `mapping_failures_by_reason`, `coverage_basis`, `n_coverage_queries`, `n_queries_all_unmapped` | ↓ failures | Per query: `reference_coverage` lists each reference's mapping status and coverage at every k. |
| Fallback % (`fallback_rate`) | Queries where the zero-hit filter fallback fired | ↓ | |
| Filter-applied rate (`filter_applied_rate`) | Queries with a metadata filter applied | context | |
| Recall-Cliff % (`recall_cliff_rate`) | A hard filter (no fallback) masked out a relevant chunk | ↓ | |
| Truncation % (`truncation_rate`) | Indexed texts longer than the encoder's `max_tokens` | ↓ | |
| Latency p50/p95 | Phase 1: `total`/`filter`/`retrieve`/`rerank`. Phase 2: `POST /query` | ↓ | `filter` is the filter-extraction overhead. |
| Memory footprint | Index and reranker memory (spec) | ↓ | Planned; only `index.disk_bytes` today. |

**Grounded generation (Phase 2)**

| Metric | Definition / Formula | Better | Notes |
|---|---|---|---|
| Numeric pass rate | The last answer number matches the last gold number within `rel_tol` 0.01 (or `abs_tol`); unit scaling allowed | ↑ | Quantitative, non-abstained, numeric gold (`n_numeric_checked`) |
| Citation precision | Valid cited `[Ref n]` holding a gold chunk / cited refs | ↑ | Answered only; refs outside the context are invalid. |
| Citation recall | Evidence items with a cited ref / evidence items | ↑ | Answered only. |
| Mis-citation rate | (cited − relevant cited) / cited | ↓ | Invalid refs count. |
| Ungrounded extrapolation rate | Answers with a number the cited context doesn't support | ↓ | Lowers `confidence`. |
| Abstention rate | Queries that abstained | context | Evidence gaps, refusals, LLM timeouts or errors |
| Abstention accuracy | `abstained == (no gold evidence in context)` | ↑ | Excludes LLM errors. |
| False-abstention rate | Abstained although gold evidence was in the context | ↓ | |
| Context evidence recall | Gold evidence items in the generation context | ↑ | |
| Timeouts / rate-limited / LLM errors / retrieval fallbacks | Counts | ↓ | |
| Confidence | 0.5 · (cited-sentence share) + 0.5 · (grounded-number share); 0 if abstained | ↑ | Per `POST /query` response |
| RAGAS Context Recall / Faithfulness / Answer Correctness | Judge scores | ↑ | Planned: `ragas_enabled: false`, `ragas` extra |

## Experiment Results (Planned)

> **Status: not yet run — populate only from summary.json with "reportable": true**

Tables 1–3 come from these commands; add `--slice qualitative|quantitative` for per-slice versions.

```bash
uv run finder-lab report --table ladder     --runs artifacts/runs/<E1> artifacts/runs/<E2> artifacts/runs/<E3> artifacts/runs/<E4> artifacts/runs/<E5> artifacts/runs/<E6> artifacts/runs/<E7> --out results/table1_ladder.md
uv run finder-lab report --table filters    --runs artifacts/runs/<text_only> artifacts/runs/<deterministic> artifacts/runs/<llm_primary> --out results/table2_filters.md
uv run finder-lab report --table embeddings --runs artifacts/runs/<voyage_4_large> artifacts/runs/<bge_m3_dense> artifacts/runs/<bge_m3_dense_sparse> artifacts/runs/<gemini_embedding_2> --out results/table3_embeddings.md
```

### Stage 1: Chunking comparison (`dev`)

| Chunking | PartialCov@5 | PartialCov@10 | PartialCov@20 | PartialCov@50 | Cov@5 | Cov@10 | Cov@20 | Cov@50 | AllEv@5 | AllEv@10 | AllEv@20 | AllEv@50 | run_id | reportable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed_512 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| layout_hybrid | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| Δ Layout − Fixed | — | — | — | — | — | — | — | — | — | — | — | — | — | — |

| Chunking | R@10 | P@10 | nDCG@10 | MRR@10 | Hit@10 | p95 ms | run_id | reportable |
|---|---|---|---|---|---|---|---|---|
| fixed_512 | — | — | — | — | — | — | — | — |
| layout_hybrid | — | — | — | — | — | — | — | — |

### Stage 2: Table 1 — E1–E7 retrieval ladder (`dev`)

| Experiment | R@10 | P@10 | nDCG@10 | MRR@10 | Hit@10 | Cov@10 | AllEv@10 | Fallback % | p95 ms | run_id | reportable |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E1 BM25 | — | — | — | — | — | — | — | — | — | — | — |
| E2 Dense | — | — | — | — | — | — | — | — | — | — | — |
| E3 BM25 + dense, RRF | — | — | — | — | — | — | — | — | — | — | — |
| E4 SPLADE | — | — | — | — | — | — | — | — | — | — | — |
| E5 Tuned BM25 + dense | — | — | — | — | — | — | — | — | — | — | — |
| E6 SPLADE + dense | — | — | — | — | — | — | — | — | — | — | — |
| E7 Best + reranker | — | — | — | — | — | — | — | — | — | — | — |

### Stage 3: Table 2 — Metadata-filter ablation (`dev`)

| Filter arm | R@10 | P@10 | nDCG@10 | MRR@10 | Hit@10 | Cov@10 | AllEv@10 | Fallback % | Recall-Cliff % | p95 ms | run_id | reportable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `text_only` | — | — | — | — | — | — | — | — | — | — | — | — |
| `deterministic` | — | — | — | — | — | — | — | — | — | — | — | — |
| `llm_primary` | — | — | — | — | — | — | — | — | — | — | — | — |

### Stage 4: Table 3 — Embedding comparison (`dev`)

| Embedding model / mode | R@10 | P@10 | nDCG@10 | MRR@10 | Hit@10 | Cov@10 | AllEv@10 | Truncation % | p95 ms | run_id | reportable |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `voyage-4-large` (dense) | — | — | — | — | — | — | — | — | — | — | — |
| `BAAI/bge-m3` (dense only) | — | — | — | — | — | — | — | — | — | — | — |
| `BAAI/bge-m3` (dense + native sparse) | — | — | — | — | — | — | — | — | — | — | — |
| `gemini-embedding-2` (dense) | — | — | — | — | — | — | — | — | — | — | — |

### Stage 5: Frozen Phase 1 (`test`)

| System | R@10 | P@10 | nDCG@10 | MRR@10 | Hit@10 | Cov@10 | AllEv@10 | Fallback % | p95 ms | run_id | reportable |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `phase1_frozen` (all) | — | — | — | — | — | — | — | — | — | — | — |
| `phase1_frozen` (qualitative) | — | — | — | — | — | — | — | — | — | — | — |
| `phase1_frozen` (quantitative) | — | — | — | — | — | — | — | — | — | — | — |

### Stage 6: Phase 2 grounded generation (`dev` & `test`)

| Split | Numeric pass | Citation P | Citation R | Mis-citation | Ungrounded extrap. | Abstention | Abstention acc. | False abstention | Ctx evidence recall | p50 / p95 ms | Timeouts | run_id | reportable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `dev` | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `test` | — | — | — | — | — | — | — | — | — | — | — | — | — |

## Reproducibility and reporting rules

These extend the [Highlights](#ai-engineering-highlights):
- Runs also record a timestamp.
- `evaluation/runner.py::non_reportable_reasons` decides reportability (stand-ins, unpinned `dataset.revision`, or a corpus from another revision).
- Misaligned chunk-ID lists raise `IndexAlignmentError`.
- Gated components without `FINDER_ALLOW_NETWORK=1` raise `NetworkDisabledError` (exit 2).

## Setup & Ops Notes

**Extras:** `dev`/`api` (tests), `retrieval` (bm25s, FAISS, Sentence Transformers, FlagEmbedding), `data` (HF `datasets`), `llm` (Gemini/Voyage), `ragas`/`graph` (optional). The core needs only `numpy`, `pydantic` and `PyYAML`; heavy backends are lazy-imported and network access is opt-in. Keep keys in an untracked `.env`.

| Variable | Needed for |
|---|---|
| `FINDER_ALLOW_NETWORK=1` | Any remote call (Hugging Face, Gemini/Voyage, SEC EDGAR, weight downloads) |
| `GEMINI_API_KEY` | `gemini-embedding-2`, the `llm_primary` filter, Phase 2 generation |
| `VOYAGE_API_KEY` | `voyage-4-large` |
| `SEC_USER_AGENT` | Optional EDGAR lookup, e.g. `"Your Name you@example.com"` |

> **uv caveats**
> - `uv sync` is exact, so repeat every extra on each sync.
> - Extras resolve together; declare any conflict under `[tool.uv] conflicts`.
> - `uv sync --offline` installs from the cache; `FINDER_ALLOW_NETWORK` doesn't gate uv.
>
> **Lockfile intentionally deferred.** The local `uv.lock` is gitignored; don't force-add it. To adopt one, drop the ignore entry, commit the output of `uv lock`, and switch CI and the [Dockerfile](Dockerfile) to `uv sync --locked`.

### API

```bash
curl -s localhost:8000/query -H 'content-type: application/json' \
  -d '{"query": "What was Apple revenue in fiscal 2023?", "ticker_hint": "AAPL", "fiscal_year_hint": 2023, "top_k": 5}'
```

Response: `{answer, citations[{chunk_id, filing_id, ticker, fiscal_year, section, start, end, text}], abstained, confidence, latency_ms}`, echoing `x-request-id`. A timeout returns the retrieved excerpts with `abstained: true`; bad input returns 422.

### Container (Phase 2)

The [Dockerfile](Dockerfile) runs `uv sync` without a lock, so images aren't reproducible yet. `EXTRAS` defaults to `api retrieval llm` (`--build-arg EXTRAS=api` for stand-ins only); indexes and weights are mounted; it serves `rag_baseline.yaml` on `0.0.0.0:8000`.

```bash
docker build -t finder-rag .
docker run -p 8000:8000 -v "$PWD/artifacts:/app/artifacts:ro" \
  -v finder-hf-cache:/home/app/.cache/huggingface -e FINDER_ALLOW_NETWORK=1 -e GEMINI_API_KEY finder-rag
```

### Deferred backlog

Stages 0–6 haven't been run yet: they need network access, model weights and a pinned `dataset.revision`. After them, commit a `uv.lock`, validate the Docker image, add the RAGAS judge and port the bounded workflow to LangGraph.

Unverified YAML assumptions: SPLADE checkpoint `naver/splade-v3`; dimensions 3072 (`gemini-embedding-2`) and 1024 (`voyage-4-large`); generation model `gemini-3.5-flash`; the ZIP member naming regex.

## License

FinDER is CC BY-NC 4.0. Data never enters Git (see [.gitignore](.gitignore)).
