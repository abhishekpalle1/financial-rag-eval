# finder-rag

End-to-end, reproducible financial RAG evaluation and serving on [FinDER](https://huggingface.co/datasets/Linq-AI-Research/FinDER) (arXiv:2504.15800).

- **Phase 1 — Retrieval:** Evaluates chunking strategies, a 7-rung retrieval ladder (E1–E7), metadata filters, and embedding models with span-level coverage metrics ([docs/Retrieval_Evaluation.md](docs/Retrieval_Evaluation.md)).
- **Phase 2 — Grounded Generation:** Serves cited answers over FastAPI from the frozen retriever and evaluates them with one shared LLM-judge call per answer ([docs/Generation_Evaluation.md](docs/Generation_Evaluation.md)).

> **Status:** Stage 1 (chunking) and Stage 2 E1–E6 (`dev`) are complete and reportable (`"reportable": true`). Stage 2 E7 and Stages 3–6 are next.

## AI Engineering Highlights

- **Leak-free evaluation:** Grouped, deduplicated ~70/30 `dev`/`test` split with an immutable `split_hash`. All tuning runs on `dev`; `evaluate --split test` exits `2` (`LeakageError`) unless `frozen: true`.
- **Provenance-gated reporting:** Every run records `config_hash`, `corpus_hash`, `split_hash`, model revisions, hardware, and `metric_schema`. Offline stand-ins or an unverified `dataset.revision` commit SHA force `"reportable": false`.
- **Span-union coverage & honest denominators:** Retrieval is scored by union of covered gold character spans (`PartialCov`, `Cov`, `AllEv`), not just chunk hits. Unmapped gold references (19.2% of `dev` refs) are reported explicitly as zero coverage instead of silently dropped.
- **Deterministic failure taxonomy:** Every failed query gets one primary root-cause tag in strict precedence (`MAPPING_ERROR` → `FILTER_CLIFF` → `CHUNKING_MISS` → `RETRIEVAL_MISS` → `RERANKER_DROP` → `CONTEXT_TRUNCATION` → `GENERATION_FAITHFULNESS` → `NUMERIC_REASONING_FAIL` → `ABSTENTION_ERROR`), turning aggregate metrics into actionable debugging signals.
- **Paired statistical testing:** 10,000-iteration sign-flip permutation tests, bootstrap 95% CIs, and fixed/regressed query diffs against E3 on both qualitative and quantitative slices.
- **Grounded, abstention-safe serving:** FastAPI `POST /query` enforces `[Ref n]` citations, checks numeric claims against cited context (±1%) for `confidence`, and abstains cleanly on weak evidence or LLM timeout (no 500s).
- **Cost-conscious LLM judging:** One judge call per answered query scores Answer Correctness and Faithfulness (computed in Python from claim verdicts). Seeded stratified sampling, generation/judge caches, `--rescore` without regenerating, and strict cost tracking (`null` when unknown, never `0`).

## Experiment Results

> Populate only from runs whose `summary.json` has `"reportable": true`.

### Stage 1: Chunking comparison (`dev`)

Both strategies use contextual header enrichment (`enriched_text`) and E3 retrieval (`BM25 + dense, RRF`) on `dev` (`n=3,993`; 820/4,278 refs unmapped = 19.2% ceiling; `deterministic` filter: 2.6% fallback, 1.5% cliff; both runs `reportable: true`). Full `@5/@10/@20/@50` and slice tables: [Fixed 512](results/20261231T110133Z_s1_fixed_512_6dde9501.md) · [Layout hybrid](results/20261230T181307Z_s1_layout_hybrid_10b2038d.md).

| Strategy | PartialCov@10 | Cov@10 | AllEv@10 | Quant AllEv@10 | CHUNKING_MISS | RETRIEVAL_MISS | p95 ms |
|---|---|---|---|---|---|---|---|
| **Fixed 512 + enrichment** | **0.3187** | 0.1908 | 0.1836 | **0.2249** | 375 | **2,043** | 26.4 |
| Layout hybrid + enrichment | 0.2969 | **0.1990** | **0.1931** | 0.1555 | **201** | 2,179 | **24.9** |

**Decision:** Selected **fixed-512 with header enrichment** for Stage 2. Although `layout_hybrid` preserved evidence better inside individual chunks (cutting `CHUNKING_MISS` from 375 to 201) and edged `Cov@10`/`AllEv@10` on qualitative queries, `fixed_512` made fewer ranking errors (`RETRIEVAL_MISS`: 2,043 vs 2,179), led `PartialCov@10` at every depth, and substantially outperformed on quantitative `AllEv@10` (0.2249 vs 0.1555).

### Stage 2: E1–E7 retrieval ladder (`dev`)

`dev` split (`n=3,993`; 820/4,278 refs unmapped = 19.2% zero-coverage ceiling; `deterministic` filter: 2.6% fallback, 1.5% cliff; `fixed_512` enriched; all completed runs `reportable: true`).

#### Table 2a — Serving quality (`@10`)

| Experiment | R@10 | P@10 | nDCG@10 | MRR@10 | Hit@10 | PartialCov@10 | AllEv@10 | Δ nDCG vs E3 | p95 ms | Report |
|---|---|---|---|---|---|---|---|---|---|---|
| E1 BM25 | 0.2963 | 0.0683 | 0.2255 | 0.2578 | 0.4566 | 0.2798 | 0.1633 | −3.35 pp | **1.5** | [20261231T233726Z_E1_BM25_b37d1131](results/20261231T233726Z_E1_BM25_b37d1131.md) |
| E2 Dense | 0.3045 | 0.0724 | 0.2279 | 0.2672 | 0.4886 | 0.2881 | 0.1565 | −3.11 pp | 31.1 | [20261231T233748Z_E2_Dense_d7b61796](results/20261231T233748Z_E2_Dense_d7b61796.md) |
| E3 BM25 + dense, RRF | 0.3384 | 0.0799 | 0.2590 | 0.3016 | 0.5216 | 0.3187 | 0.1836 | baseline | 36.3 | [20261231T233953Z_E3_BM25_dense_RRF_6dde9501](results/20261231T233953Z_E3_BM25_dense_RRF_6dde9501.md) |
| E4 SPLADE | 0.3118 | 0.0713 | 0.2383 | 0.2757 | 0.4784 | 0.2992 | 0.1791 | −2.07 pp | 25.5 | [20261231T234316Z_E4_SPLADE_227cf051](results/20261231T234316Z_E4_SPLADE_227cf051.md) |
| **E5 Tuned BM25 + dense** | **0.3582** | **0.0835** | **0.2754** | **0.3205** | **0.5474** | **0.3365** | **0.1973** | **+1.64 pp** | 40.5 | [20261231T234502Z_E5_Tuned_BM25_dense_89f70349](results/20261231T234502Z_E5_Tuned_BM25_dense_89f70349.md) |
| E6 SPLADE + dense | 0.3468 | 0.0801 | 0.2619 | 0.3019 | 0.5360 | 0.3293 | 0.1951 | +0.29 pp | 67.1 | [20261231T234712Z_E6_SPLADE_dense_f9edca2d](results/20261231T234712Z_E6_SPLADE_dense_f9edca2d.md) |
| E7 Best + reranker | — | — | — | — | — | — | — | — | — | — |

#### Table 2b — Depth headroom (`AllEv@k`, `R@50`) and slice breakdown (`nDCG@10`)

| Experiment | AllEv@5 | AllEv@10 | AllEv@20 | AllEv@50 | R@50 | Qual nDCG@10 | Quant nDCG@10 |
|---|---|---|---|---|---|---|---|
| E1 BM25 | 0.1145 | 0.1633 | 0.2274 | 0.3454 | 0.5358 | 0.2338 | 0.1941 |
| E2 Dense | 0.1019 | 0.1565 | 0.2261 | 0.3559 | 0.5661 | 0.2225 | 0.2486 |
| E3 BM25 + dense, RRF | 0.1270 | 0.1836 | 0.2702 | 0.3952 | 0.6082 | 0.2598 | 0.2560 |
| E4 SPLADE | 0.1232 | 0.1791 | 0.2512 | 0.3701 | 0.5607 | 0.2520 | 0.1868 |
| **E5 Tuned BM25 + dense** | **0.1392** | **0.1973** | **0.2757** | 0.3994 | 0.6131 | **0.2773** | **0.2683** |
| E6 SPLADE + dense | 0.1325 | 0.1951 | 0.2750 | **0.4030** | **0.6135** | 0.2691 | 0.2344 |
| E7 Best + reranker | — | — | — | — | — | — | — |

**Takeaways:**
- **Why hybrid wins:** Single retrievers specialize—**E2 Dense** beats lexical/sparse models on quantitative queries (`0.2486` vs `0.1941` BM25 and `0.1868` SPLADE), while **E4 SPLADE** beats E2 Dense on qualitative queries (`0.2520` vs `0.2225`). Combining them in **E5** wins overall and on both slices.
- **Reranker headroom:** On E5, `AllEv` rises from **0.1973 (`@10`) to 0.3994 (`@50`)** (+20.2 pp) and `Recall` jumps from **0.3582 (`@10`) to 0.6131 (`@50`)** (E6 slightly edges both at `@50`: **0.4030** `AllEv@50`, **0.6135** `R@50`), leaving substantial candidate-pool upside for E7.

### Stage 3: Metadata-filter ablation (`dev`) — pending

| Filter arm | R@10 | P@10 | nDCG@10 | MRR@10 | Hit@10 | Cov@10 | AllEv@10 | Fallback % | Recall-Cliff % | p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| `text_only` | — | — | — | — | — | — | — | — | — | — |
| `deterministic` | — | — | — | — | — | — | — | — | — | — |
| `llm_primary` | — | — | — | — | — | — | — | — | — | — |

### Stage 4: Embedding comparison (`dev`) — pending

| Embedding model / mode | R@10 | P@10 | nDCG@10 | MRR@10 | Hit@10 | Cov@10 | AllEv@10 | Truncation % | p95 ms |
|---|---|---|---|---|---|---|---|---|---|
| `voyage-4-large` (dense) | — | — | — | — | — | — | — | — | — |
| `BAAI/bge-m3` (dense only) | — | — | — | — | — | — | — | — | — |
| `BAAI/bge-m3` (dense + native sparse) | — | — | — | — | — | — | — | — | — |
| `gemini-embedding-2` (dense) | — | — | — | — | — | — | — | — | — |

### Stage 5: Frozen Phase 1 (`test`) — pending

| System | R@10 | P@10 | nDCG@10 | MRR@10 | Hit@10 | Cov@10 | AllEv@10 | p95 ms | Report |
|---|---|---|---|---|---|---|---|---|---|
| `phase1_frozen` (all / qual / quant) | — | — | — | — | — | — | — | — | — |

### Stage 6: Grounded Generation (`dev` / `test`) — pending

| Metric | Dev | Test |
|---|---|---|
| Answer Correctness | — | — |
| Faithfulness | — | — |
| Citation Alignment | — | — |
| Abstention Rate | — | — |
| Context AllEv | — | — |
| p95 Latency (ms) | — | — |
| Cost / Query | — | — |
| Error Rate | — | — |
| Queries evaluated / Judge rubric | — | — |

## Experiment Plan

Stages 0–4 use `dev` only; `test` is locked behind `frozen: true`. Full Stage 0–6 commands, config-edit notes, and provenance verification: [docs/Experiment_Commands.md](docs/Experiment_Commands.md).

| Stage | Purpose | Status | Outcome / Gate |
|---|---|---|---|
| **0 Data prep** | Pinned FinDER + `10-k.zip` → parsed corpus, mapped gold spans, grouped ~70/30 split (seed 42) | Done | `filings.jsonl`, `queries.jsonl`, `gold.jsonl`, `answers.jsonl`, immutable `splits.json` |
| **1 Chunking** | `layout_hybrid` vs `fixed_512` (both enriched, E3 retrieval) | Done | **Winner:** `fixed_512` enriched |
| **2 Retrieval ladder** | E1–E7: BM25, dense, SPLADE, hybrids, tuned, + reranker (`deterministic` filter) | E1–E6 done | **Leading:** E5 tuned BM25 + dense; E7 pending |
| **3 Filters** | `text_only` vs `deterministic` vs `llm_primary` | Pending | Compare Recall-Cliff % and quality |
| **4 Embeddings** | `bge-m3` (dense / dense+sparse), `gemini-embedding-2`, `voyage-4-large` | Pending | Compare quality and Truncation % |
| **5 Freeze & test** | Single final Phase 1 evaluation on held-out `test` | Pending | `configs/phase1_frozen.yaml` (`frozen: true`) |
| **6 Generation & API** | Cited answers + LLM-judge eval + FastAPI service | Pending | Reportable `dev`/`test` runs + human judge audit |

## Metrics

Full formulas, worked examples, and judge prompt/schema live in [docs/Retrieval_Evaluation.md](docs/Retrieval_Evaluation.md) and [docs/Generation_Evaluation.md](docs/Generation_Evaluation.md).

### Phase 1 — Retrieval

Scores are per-query means at `k ∈ {5, 10, 20, 50}` on `all`, `qualitative`, and `quantitative` slices. Chunk-level relevance is binary (`≥ 20` char overlap with evaluable gold spans); reference coverage is span-union.

| Metric | Definition | Better | Notes |
|---|---|---|---|
| Recall@k | (relevant chunks in top k) / R | ↑ | Depends on chunk size. |
| Precision@k | (relevant chunks in top k) / k | ↑ | |
| nDCG@k | Binary-gain DCG@k / ideal DCG over min(R, k) | ↑ | E5 tuning objective (`ndcg@10`). |
| MRR@k | 1 / rank of first relevant chunk in top k (0 if none) | ↑ | Headline tables use `MRR@10`. |
| Hit@k | 1 if any relevant chunk is in top k | ↑ | |
| MAP@k | Σ Precision@i · rel(i) for i ≤ k, / min(R, k) | ↑ | |
| PartialCov@k | Mean over references of \|∪ (top-k chunk spans ∩ R)\| / \|R\| | ↑ | Span union; redundant overlaps add nothing. |
| Cov@k | (references with coverage(R) = 1) / references | ↑ | Strict 100% reference coverage. |
| AllEv@k | 1 if every reference has coverage(R) = 1 | ↑ | `allev@10 < 1` marks a failure. |

### Phase 2 — Grounded Generation

One shared judge call per answered query (`prompt_version: judge-v2`) returns a binary correctness verdict, unverifiable claims, `review_required`, and claim-level support verdicts; every other metric is computed locally.

| Metric | Definition | Better | Notes |
|---|---|---|---|
| **Answer Correctness** | Σ correct / scored queries vs. FinDER reference (abstentions & errors score 0) | ↑ | Unverifiable claims are logged but don't fail correctness by themselves; judge errors are unscored with bounds reported. |
| **Faithfulness** | Mean over judged answers (≥ 1 claim) of supported distinct claims / distinct claims | ↑ | Judged strictly against the exact trimmed context sent to the generator. |
| Citation Alignment | Deduplicated cited refs containing a gold chunk / cited refs | ↑ | Invalid ref IDs stay in denominator. |
| Abstention Rate | Genuine abstentions / evaluated queries | context | Excludes generation errors; lower isn't automatically better. |
| Context AllEv | Span-union coverage over chunks delivered in full to the generator | ↑ | Unmapped refs count as 0. |
| p50 / p95 latency (ms) | Filter + retrieval (+ rerank) + assembly + generation (+ reformulations) | ↓ | Excludes judging and cache hits. |
| Cost / Query | Billable tokens × per-model rate ÷ evaluated queries | ↓ | Cache hits are free; missing rates report `null`, never `0`. |
| Error Rate | Generation errors / evaluated queries | ↓ | Judge errors reported separately (mark run incomplete). |

**Models & pricing** (`configs/generation/rag_baseline.yaml`, Standard tier USD/1M tokens, checked 2026-12-30):

| Role | Model | Input / Output / Thinking | Max calls / query |
|---|---|---|---|
| Generator | `gemini-3.5-flash-lite` | 0.30 / 2.50 / 2.50 | 1 (`single_pass`, deterministic filter) |
| Judge | `gemini-3.1-flash-lite` | 0.25 / 1.50 / 1.50 | 1 per answered query (no retries) |

Both models are Gemini Flash-Lite tiers; treat judge scores as provisional until validated on a human-reviewed `dev` sample ([protocol](docs/Generation_Evaluation.md#8-limitations-and-human-validation)).

## Quickstart & API

```bash
uv venv                                   # Python 3.11+
uv sync --extra dev --extra api           # tests, dry-runs, offline smoke flow
uv run python -m pytest                   # unit, integration, and CLI end-to-end tests
uv run ruff check src tests               # lint (line length 100)
uv sync --extra dev --extra api --extra data --extra retrieval --extra llm   # real backends
```

**Serve & query (Phase 2):**

```bash
uv run finder-lab serve --config configs/generation/rag_baseline.yaml --port 8000

curl -s localhost:8000/query -H 'content-type: application/json' \
  -d '{"query": "What was Apple revenue in fiscal 2023?", "ticker_hint": "AAPL", "fiscal_year_hint": 2023, "top_k": 5}'
```

Returns `{answer, citations[{chunk_id, filing_id, ticker, fiscal_year, section, start, end, text}], abstained, confidence, latency_ms}` with echoed `x-request-id`. Timeouts return retrieved excerpts with `abstained: true`; bad input returns `422`.

**Docker:**

```bash
docker build -t finder-rag .
docker run -p 8000:8000 -v "$PWD/artifacts:/app/artifacts:ro" \
  -v finder-hf-cache:/home/app/.cache/huggingface -e FINDER_ALLOW_NETWORK=1 -e GEMINI_API_KEY finder-rag
```

## CLI & Operations

`uv run finder-lab <command> --config <yaml> [-o key.path=value ...] [--dry-run]` (configs chain via `extends:`). See [docs/Experiment_Commands.md](docs/Experiment_Commands.md) for the full Stage 0–6 command sequence and dataset-provenance walkthrough.

- **Pipeline commands:** `download`, `verify-data`, `inspect-data`, `prepare`, `split`, `chunk`, `index`, `tune`, `evaluate` (`--phase 1|2`, `--split dev|test`, `--rescore RUN_DIR`), `compare`, `report` (`--table ladder|filters|embeddings|chunking|generation` or `--backfill`), `serve`.
- **Outputs:** `artifacts/runs/<run_id>/` (`summary.json`, `run.json`, `config.json`, `per_query.jsonl`, `failures.jsonl`, `failure_audit_sample.jsonl`) plus `results/<run_id>.json` and `results/<run_id>.md`.
- **Report tables:**

```bash
uv run finder-lab report --table ladder     --runs artifacts/runs/<E1> ... <E7> --out results/table1_ladder.md
uv run finder-lab report --table filters    --runs artifacts/runs/<text_only> <deterministic> <llm_primary> --out results/table2_filters.md
uv run finder-lab report --table embeddings --runs artifacts/runs/<voyage_4_large> <bge_m3_dense> <bge_m3_dense_sparse> <gemini_embedding_2> --out results/table3_embeddings.md
uv run finder-lab report --table generation --runs artifacts/runs/<gen_dev> <gen_test> --out results/stage6_generation.md
```

**Environment variables** (keep in an untracked `.env`; network access is opt-in):

| Variable | Needed for |
|---|---|
| `FINDER_ALLOW_NETWORK=1` | Any remote call (Hugging Face, Gemini/Voyage, SEC EDGAR, weight downloads) |
| `HF_TOKEN` | `download` / `verify-data` (gated FinDER dataset) |
| `GEMINI_API_KEY` | `gemini-embedding-2`, `llm_primary` filter, Phase 2 generator & judge |
| `VOYAGE_API_KEY` | `voyage-4-large` |
| `SEC_USER_AGENT` | Optional EDGAR lookup |

**Dataset provenance:** A run is reportable only if `dataset.revision` in [configs/base.yaml](configs/base.yaml) is a full 40-character commit SHA of `Linq-AI-Research/FinDER`, `download`/`verify-data` matches upstream `10-k.zip` SHA-256 and canonical QA record hashes, and `prepare` propagates the verified manifest into `corpus_manifest.json`. Smoke runs ([configs/smoke/fixture.yaml](configs/smoke/fixture.yaml)) use offline stand-ins and are never reportable.

**Next / backlog:**
- Run **E7** (reranker on top of E5), **Stage 3** (filter ablation), **Stage 4** (embeddings), **Stage 5** (freeze & `test`), and **Stage 6** (Phase 2 generation).
- Re-check `generation.pricing` rates and model availability before paid Phase 2 runs, then validate the judge on a human-reviewed `dev` sample.
- Commit `uv.lock` and switch CI/Dockerfile to `uv sync --locked`; optionally port the bounded workflow to LangGraph.

## License

FinDER is CC BY-NC 4.0. Data never enters Git (see [.gitignore](.gitignore)).
