# finder-rag

Reproducible financial retrieval and grounded generation on [FinDER](https://huggingface.co/datasets/Linq-AI-Research/FinDER) (arXiv:2504.15800); spec: [docs/FinDER_Retrieval_Spec.md](docs/FinDER_Retrieval_Spec.md).
- **Phase 1** researches retrieval: chunking, the E1–E7 ladder, filters and embeddings, with no LLM answers.
- **Phase 2** serves cited answers from the frozen retriever through FastAPI, and evaluates them with one shared LLM-judge call per answer ([docs/Generation_Evaluation.md](docs/Generation_Evaluation.md)).

> **Status: no experiment has been run.** `results/` has no numbers. Cite only runs whose `summary.json` has `"reportable": true`.

## AI Engineering Highlights

- **Leak-free splits.** A grouped, deduplicated ~70/30 `dev`/`test` split that can't be overwritten (`split_hash`). All tuning uses `dev`. `tune`/`evaluate --split test` exit 2 (`LeakageError`) unless the config sets `frozen: true`.
- **Provenance-gated reporting.** Runs record `config_hash`, `corpus_hash`, `split_hash`, model revisions, hardware and the `metric_schema` version. Offline stand-ins, or a corpus not verifiably built from the pinned `dataset.revision` commit SHA (see [Dataset provenance](#dataset-provenance)), force `"reportable": false`. `compare`/`report` refuse runs from an older metric schema.
- **Paired statistics.** Sign-flip permutation tests (10,000 permutations) and bootstrap 95% CIs against E3, plus fixed/regressed query diffs, for each of the qualitative and quantitative slices.
- **Failure taxonomy.** One deterministic tag per failed query: `MAPPING_ERROR` → `FILTER_CLIFF` → `CHUNKING_MISS` → `RETRIEVAL_MISS` → `RERANKER_DROP` → `CONTEXT_TRUNCATION` → `GENERATION_FAITHFULNESS` → `NUMERIC_REASONING_FAIL` → `ABSTENTION_ERROR`. Unmapped and ambiguous gold is reported explicitly: kept out of chunk-level metrics, counted with zero coverage in PartialCov/Cov/AllEv, never silently scored as irrelevant.
- **Grounded generation.** Required `[Ref n]` citations; numbers are checked against the cited context (±1%) to set the API `confidence`. Weak evidence or an LLM timeout leads to abstention, never a 500. At most 2 reformulations.
- **Budget-conscious generation eval.** One shared judge call per answer scores Answer Correctness and Faithfulness (computed in Python from the claim verdicts); every other metric is computed locally. Seeded stratified sampling, generation and judge caches, `--rescore` without regenerating, and token/cost tracking that reports an unknown cost as unknown, never 0.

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

Commands: `download`, `verify-data` (`--no-stamp`), `inspect-data`, `prepare`, `split`, `chunk`, `index`, `tune`, `evaluate` (`--phase 1|2`, `--split dev|test`, `--rescore RUN_DIR`), `compare`, `report` (`--table ladder|filters|embeddings|chunking|generation`, or `--backfill [--runs-dir DIR] [--results-dir DIR] [--runs RUN_DIR ...] [--dry-run]`), `serve` (`GET /health`, `POST /query`). `compare` and `report` exit 2 (`MetricSchemaError`) on runs not computed under the current metric schema (v2), or for Phase 2 the current generation eval schema (v2), unless given `--allow-metric-schema-mismatch`.

**Where outputs go:** `artifacts/runs/<run_id>/` (`summary.json`, `run.json`, `config.json`, `per_query.jsonl`, `failures.jsonl`, `failure_audit_sample.jsonl`) plus `results/<run_id>.json` and `results/<run_id>.md`, where `<run_id>` = `<UTC timestamp>_<run_name slug>_<config_hash[:8]>`. Every `evaluate` (and `--rescore`) writes both: the JSON is exactly what `evaluate` prints (Phase 1: `run_id`, `run_dir`, `reportable`, `non_reportable_reasons` and the `all`/`qualitative`/`quantitative` metric dicts; Phase 2: `summary.json` minus `qrels`/`skipped_query_ids`), and the Markdown has the run bullets, the @10 slice table (fallback %, cliff %, p95 ms), a metrics-by-k table (every metric at @5/@10/@20/@50; `—` only where a value is missing, e.g. no query in the slice defines it or the run predates a metric) and failure tags (Phase 2: the Stage 6 table). `report --backfill` rebuilds them from `artifacts/runs/`: it writes missing JSON, keeps existing JSON and rewrites every Markdown file. Chunks go to `artifacts/chunks/<strategy>/`; indexes to `artifacts/indexes/<strategy>/<strategy>__<text_field>/` (`chunking.max_filings: N` appends `__first<N>`). Phase 2 caches generations and judgments in `artifacts/cache/` (`paths.cache_dir`).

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
| 6 Generate & serve | Answer quality and the API | `evaluate --phase 2` (sample, e.g. 200 `dev` queries) → `report --table generation`, `serve`, [Docker](#container-phase-2) | Reportable `dev`/`test` runs: real generator and LLM judge, complete judging, judge validated on a human-reviewed sample. `POST /query` cites or abstains. |

**Stage 0 data files** (`data/processed/`):

| File | Role | Used by |
|---|---|---|
| `filings.jsonl` | Corpus: parsed 10-K filings extracted from `10-k.zip` | `chunk`, `index`, and linking `gold.jsonl` references to filing spans |
| `queries.jsonl` | The questions being evaluated | Retrieval and generation |
| `gold.jsonl` | Retrieval ground truth: the filing and source spans each reference maps to | Chunk-level qrels; span-based reference coverage; Phase 2 citation alignment and context coverage |
| `answers.jsonl` | Generation ground truth: the expected final answer, kept apart from queries | Phase 2 judge only (Answer Correctness); never sent to the generator |

Unmapped `gold.jsonl` references have no span in `filings.jsonl`, so no local retriever can find them.
- **Chunk-level metrics** (Recall, Precision, nDCG, MRR, Hit, MAP) leave them out of the denominators and report them in `excluded_by_reason`.
- **Reference coverage** (PartialCov, Cov, AllEv) keeps them in the denominator with zero coverage, and reports them in `qrels.references` (`n_unmapped`, `mapping_failure_rate`).
- Check `n_excluded_queries` and `mapping_failure_rate` alongside recall.

**Config edits:**
- **Stage 2:** Copy `tuning.json` `overrides` (`index.bm25.k1`, `index.bm25.b`, fusion weights) into `e5_tuned.yaml`, and point `e7_reranked.yaml` at the best of E1–E6.
- **Unexpected winners:** propagate them through `base.yaml` (`chunking`, `index.text_field`), the `extends:` of `configs/filters/*`, or `-o filter.mode=<mode>` on `configs/embeddings/*`.
- **Freeze:** set the winners and `frozen: true` in [configs/phase1_frozen.yaml](configs/phase1_frozen.yaml).
- **Phase 2:** [rag_baseline.yaml](configs/generation/rag_baseline.yaml) sets `workflow: single_pass` (`bounded` is an optional experiment), the generator `generation.llm.model: gemini-3.5-flash-lite`, `generation.judge` (independent model `gemini-3.1-flash-lite`, timeout, token limit, `prompt_version: judge-v2`, cache) and `generation.pricing` (per-model rates with a `source` and check date). A model, or a token type, without a rate is reported as unknown cost, never 0. See [Phase 2 models and pricing](#phase-2-models-and-pricing).

```bash
# Stage 0: prep (download needs network + HF_TOKEN; see Dataset provenance below)
FINDER_ALLOW_NETWORK=1 uv run finder-lab download --config configs/base.yaml   # needs a 40-char SHA in dataset.revision; verifies hashes against that commit
FINDER_ALLOW_NETWORK=1 uv run finder-lab verify-data --config configs/base.yaml   # alternative: verify raw files already on disk (no re-download)
uv run finder-lab inspect-data --config configs/base.yaml   # n_with_ticker/n_with_year confirm member_pattern; checksums; dataset_reportability.reasons must be []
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

# Stage 2: retriever comparison, E1–E7 (dev, fixed-512 with header enrichment)
uv run finder-lab index --config configs/retrieval/e6_splade_dense.yaml --missing-only   # reuse BM25/BGE-M3, add SPLADE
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

# Stage 6: Phase 2 (dev sample first; same seed => same query IDs for every system)
uv run finder-lab evaluate --config configs/generation/rag_baseline.yaml --phase 2 --split dev --dry-run   # llm_calls_per_query_max
uv run finder-lab evaluate --config configs/generation/rag_baseline.yaml --phase 2 --split dev \
  -o evaluation.max_queries=200 -o evaluation.subset_seed=42 -o evaluation.stratify=true
uv run finder-lab evaluate --config configs/generation/rag_baseline.yaml --rescore artifacts/runs/<gen_dev>   # re-judge, no regeneration
uv run finder-lab evaluate --config configs/generation/rag_baseline.yaml --phase 2 --split test   # needs frozen: true
uv run finder-lab report --table generation --runs artifacts/runs/<gen_dev> artifacts/runs/<gen_test> --out results/stage6_generation.md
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
| Precision@k | (relevant chunks in top k) / k | ↑ | |
| nDCG@k | Binary-gain DCG@k / ideal DCG over min(R, k) | ↑ | `ndcg@10` is the E5 tuning objective. |
| MRR@k | 1 / rank of the first relevant chunk in the top k (0 if none) | ↑ | Headline tables use MRR@10. |
| Hit@k | 1 if any relevant chunk is in the top k | ↑ | |
| MAP@k | Σ Precision@i · rel(i) for i ≤ k, / min(R, k) | ↑ | |
| PartialCov@k | Mean over references of coverage(R) = \|∪ (top-k chunk spans ∩ R)\| / \|R\| | ↑ | Span union, so overlaps and redundant chunks add nothing. Metric schema v2. |
| Cov@k | (references with coverage(R) = 1) / references | ↑ | Strict: 100% of the reference text. Always ≤ PartialCov@k. v1 used reference-hit. |
| AllEv@k | 1 if every reference has coverage(R) = 1 | ↑ | `allev@10 < 1` marks a failure. |

Every metric above is computed at every `evaluation.k_values` cutoff (5, 10, 20, 50 by default; 10 is always included).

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
| Latency p50/p95 | Phase 1: `total`/`filter`/`retrieve`/`rerank`. Phase 2: see below | ↓ | `filter` is the filter-extraction overhead. |
| Memory footprint | Index and reranker memory (spec) | ↓ | Planned; only `index.disk_bytes` today. |

**Grounded generation (Phase 2)** — generation eval schema v2. [docs/Generation_Evaluation.md](docs/Generation_Evaluation.md) calculates every metric on a worked example and gives the exact judge prompt and response schema.

One shared judge call per answered query (`generation.judge`: explicit provider/model, temperature 0, timeout, token limit, `prompt_version: judge-v2`, cache; no retries) returns a 0/1 correctness verdict, the claims the reference can't verify, a `review_required` flag, and claim-level support judgments. Every other metric is computed locally, with no LLM call. Each query has one outcome:
- **answered:** judged.
- **abstained:** genuine; `no_evidence`, `insufficient_evidence`, `model_refusal` or `no_valid_citations`.
- **generation_error:** `timeout`, `rate_limited` or `llm_error`.

| Metric | Definition / Formula | Better | Notes |
|---|---|---|---|
| **Answer Correctness** | Σ correct / scored queries. The judge compares the answer with the FinDER reference; abstentions and generation errors score 0 | ↑ | The rubric covers values and calculations, currency/scale, fiscal periods, sign/direction, % vs percentage points, qualitative conclusions, material omissions and contradicted claims. A claim the reference neither supports nor contradicts is **unverifiable**: it is listed in `unverifiable_claims` and named in the reason, but never makes the answer incorrect by itself (judge-v2). Judge failures are unscored (never correct), with `lower_bound`/`upper_bound` reported. |
| **Faithfulness** | Mean over judged answers with ≥ 1 claim of (supported distinct claims / distinct claims) | ↑ | Judged only against the **exact context given to the generator** (after trimming), never against the reference: a reference-correct claim the context doesn't support still lowers it. Computed in Python; the model's own score is ignored. No-claim answers are excluded (`n_no_claims`), never scored 1.0. |
| Citation Alignment | Mean over answered queries with ≥ 1 citation and mapped gold of (deduplicated cited refs whose fully supplied chunks include a gold chunk / cited refs) | ↑ | Invalid ref IDs stay in the denominator. Measures gold-evidence alignment, not support for each claim. Also reports `n_uncited` and `n_no_valid_citations`. |
| Abstention Rate | Genuine abstentions / evaluated queries | context | `abstention.reasons` counts each reason. Errors are excluded. Lower isn't automatically better. |
| Context AllEv (PartialCov, Cov) | The Phase 1 span-union coverage over the chunks whose text reached the generator in full | ↑ | Unmapped references count as 0. Pre-generation abstentions have no context. |
| p50 / p95 latency (ms) | Filter + retrieval (+ rerank) + context assembly + generation (+ reformulations) | ↓ | Excludes judging (reported separately) and generation cache hits. |
| Tokens, Cost / Query | Generation, reformulation, filter and judge tokens; cost = input × input rate + output × output rate + thinking × thinking rate (+ tool-use tokens), each at the calling model's rate; ÷ evaluated queries | ↓ | Billable calls only; cache hits are free. Thinking tokens are counted once (Gemini reports them apart from output). `null` (unknown) when usage or a needed rate is missing; never 0 by default. |
| Error Rate | Generation errors / evaluated queries | ↓ | `generation_by_kind`; judge errors are reported separately and make the run incomplete. |
| Judge success rate | Judge responses that parsed and validated / judge requests | ↑ | Diagnostic. Invalid JSON or a missing field is an error, never a pass. |

The heuristic v1 metrics (numeric pass, citation P/R, mis-citation, ungrounded extrapolation, abstention accuracy, false abstention) and the RAGAS path were removed. `confidence` remains only an API field. Old v1 runs are kept but aren't comparable with v2 runs.

**Material unverifiable claims.** When an unverifiable claim materially affects the answer's conclusion (e.g. it is the stated reason the question asks for), the judge sets `review_required: true`. The binary score still follows the same rule for every answer: `correct = 1` only if the required information agrees with the reference and no material claim is contradicted. `review_required` is an audit count (`answer_correctness.n_review_required`, alongside `n_with_unverifiable_claims`), not a metric, and doesn't change reportability; flagged rows go to the human-validation sample.

### Phase 2 models and pricing

| Role | Model (`configs/generation/rag_baseline.yaml`) | Input / Output / Thinking (USD per 1M tokens) | Calls |
|---|---|---|---|
| Generator | `generation.llm.model: gemini-3.5-flash-lite` | 0.30 / 2.50 / 2.50 | ≤ 1 per query (`single_pass`, deterministic filter) |
| Judge (correctness + faithfulness) | `generation.judge.model: gemini-3.1-flash-lite` | 0.25 / 1.50 / 1.50 | ≤ 1 per answered query, no retries |

- **Why:** both are low-cost Flash-Lite tiers, suitable for a small, reproducible portfolio run. The judge is a different, cheaper model than the generator and only has to fill a fixed JSON schema. The two models are configured independently.
- **Pricing:** Standard-tier text rates from the [Gemini Developer API pricing page](https://aistudio.google.com/docs/pricing), checked 2026-12-30. Output prices include thinking tokens, so thinking is priced at the output rate exactly once. Implicit context-cache discounts aren't modelled, so cost is an upper bound. Re-check the rates before each paid run.
- **Same-provider bias:** generator and judge are both Gemini models, which may share blind spots or favour similar phrasing. Treat judge scores as provisional until the [human validation](docs/Generation_Evaluation.md#8-limitations-and-human-validation) on a `dev` sample.
- **Availability:** a configured model ID doesn't guarantee that the model is available to your key, region or tier. An unavailable model surfaces as `llm_error` (generation) or a judge error (run incomplete), never as a score.
- **Rubric version and caching:** the judge cache key includes the provider, model, settings, `prompt_version`, the exact prompt and the response schema, so `judge-v2` never reuses `judge-v1` verdicts. The generation cache key has no judge fields, so cached generations are reused, and `evaluate --rescore <run_dir>` re-judges a saved run's answers without generating again. Runs judged under different rubric versions aren't comparable; `report --table generation` shows a "Judge rubric" row and warns when they differ.
- **Not validated:** the judge-v2 rubric is tested only offline with mocked responses. It hasn't been validated on FinDER.

## Experiment Results (Planned)

> **Status: not yet run — populate only from summary.json with "reportable": true**

Tables 1–3 come from these commands; add `--slice qualitative|quantitative` for per-slice versions.

```bash
uv run finder-lab report --table ladder     --runs artifacts/runs/<E1> artifacts/runs/<E2> artifacts/runs/<E3> artifacts/runs/<E4> artifacts/runs/<E5> artifacts/runs/<E6> artifacts/runs/<E7> --out results/table1_ladder.md
uv run finder-lab report --table filters    --runs artifacts/runs/<text_only> artifacts/runs/<deterministic> artifacts/runs/<llm_primary> --out results/table2_filters.md
uv run finder-lab report --table embeddings --runs artifacts/runs/<voyage_4_large> artifacts/runs/<bge_m3_dense> artifacts/runs/<bge_m3_dense_sparse> artifacts/runs/<gemini_embedding_2> --out results/table3_embeddings.md
```

### Stage 1: Chunking comparison (`dev`)

Both strategies use contextual header enrichment.

Reports · [Fixed 512](results/20261231T110133Z_s1_fixed_512_6dde9501.md) · [Layout hybrid](results/20261230T181307Z_s1_layout_hybrid_10b2038d.md)

#### 1. Overall comparison at k=10

| Metric | Fixed 512 + Enrichment | Layout Hybrid + Enrichment | Winner |
|---|---|---|---|
| Recall@10 | **0.3384** | 0.3305 | Fixed |
| Precision@10 | **0.0799** | 0.0593 | Fixed |
| nDCG@10 | **0.2590** | 0.2429 | Fixed |
| MRR@10 | **0.3016** | 0.2583 | Fixed |
| Hit@10 | **0.5216** | 0.4538 | Fixed |
| PartialCov@10 | **0.3187** | 0.2969 | Fixed |
| Cov@10 | 0.1908 | **0.1990** | Layout |
| AllEv@10 | 0.1836 | **0.1931** | Layout |
| p95 latency | 26.4 ms | **24.9 ms** | Layout |

#### 2. Coverage across retrieval depths

##### Complete reference coverage — Cov@k

| k | Fixed enriched | Layout enriched | Δ Layout − Fixed |
|---|---|---|---|
| 5 | 0.1315 | **0.1500** | +1.85 pp |
| 10 | 0.1908 | **0.1990** | +0.82 pp |
| 20 | **0.2804** | 0.2620 | −1.84 pp |
| 50 | **0.4071** | 0.3640 | −4.31 pp |

##### All evidence covered — AllEv@k

| k | Fixed enriched | Layout enriched | Winner |
|---|---|---|---|
| 5 | 0.1270 | **0.1458** | Layout |
| 10 | 0.1836 | **0.1931** | Layout |
| 20 | **0.2702** | 0.2544 | Fixed |
| 50 | **0.3952** | 0.3539 | Fixed |

##### Partial reference coverage — PartialCov@k

| k | Fixed enriched | Layout enriched | Winner |
|---|---|---|---|
| 5 | **0.2458** | 0.2322 | Fixed |
| 10 | **0.3187** | 0.2969 | Fixed |
| 20 | **0.4136** | 0.3772 | Fixed |
| 50 | **0.5306** | 0.4868 | Fixed |

#### 3. Qualitative vs quantitative queries

| Metric @10 | Fixed enriched | Layout enriched | Winner |
|---|---|---|---|
| Qualitative Cov | 0.1826 | **0.2095** | Layout |
| Qualitative AllEv | 0.1736 | **0.2022** | Layout |
| Quantitative Cov | **0.2249** | 0.1555 | Fixed |
| Quantitative AllEv | **0.2249** | 0.1555 | Fixed |
| Quantitative nDCG | **0.2560** | 0.2044 | Fixed |
| Quantitative Hit | **0.5155** | 0.4345 | Fixed |

#### Stage 2 selection

We selected **fixed-512 with header enrichment** for Stage 2 based on the dev-set results.

- **Ranking quality** — Fixed-512 achieved higher nDCG@10 (0.2590 vs 0.2429), MRR@10 (0.3016 vs 0.2583), and Hit@10 (0.5216 vs 0.4538).
- **Partial evidence coverage** — Fixed-512 led at every evaluated depth, including PartialCov@10 (0.3187 vs 0.2969).
- **Quantitative retrieval** — Fixed-512 achieved higher quantitative Cov@10 (0.2249 vs 0.1555) and nDCG@10 (0.2560 vs 0.2044). This matters for financial questions that require retrieving the correct figures.

Layout hybrid led on overall Cov@5 and Cov@10, including qualitative Cov@10. We prioritized ranking quality, partial coverage, and quantitative retrieval for the financial RAG baseline. These are observed dev-set differences. Paired significance testing and held-out evaluation are needed to assess how reliably they generalize.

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

### Stage 6 — Grounded Generation

Generated with `uv run finder-lab report --table generation --runs artifacts/runs/<gen_dev> artifacts/runs/<gen_test>`. Record the sample size and seed: a sampled score isn't a full-split result.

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
| Queries evaluated | — | — |
| Judge rubric | — | — |
| run_id | — | — |
| reportable | — | — |

Diagnostics in each run's `summary.json`:
- counts: evaluated queries and the `sample` block;
- quality detail: Context PartialCov / Cov, `answer_correctness` bounds and counts (including `n_with_unverifiable_claims` and `n_review_required`), judge success rate and coverage;
- latency: p50;
- tokens and paid calls by role;
- outcomes: abstention reasons, generation errors and judge errors by kind;
- per-slice scores.

## Reproducibility and reporting rules

These extend the [Highlights](#ai-engineering-highlights):
- Runs also record a timestamp.
- `evaluation/runner.py::non_reportable_reasons` decides reportability (stand-ins, or dataset reasons from `ingestion/provenance.py::dataset_reasons`: unpinned or non-SHA `dataset.revision`, no corpus manifest, a corpus from another revision, or unverified/mismatched provenance hashes).
- Misaligned chunk-ID lists raise `IndexAlignmentError`.
- Gated components without `FINDER_ALLOW_NETWORK=1` raise `NetworkDisabledError` (exit 2).

## Setup & Ops Notes

**Extras:** `dev`/`api` (tests), `retrieval` (bm25s, FAISS, Sentence Transformers, FlagEmbedding), `data` (HF `datasets`), `llm` (Gemini/Voyage; also the Phase 2 judge), `ragas`/`graph` (optional; `ragas` is declared but unused, since the shared judge replaces it). The core needs only `numpy`, `pydantic` and `PyYAML`; heavy backends are lazy-imported and network access is opt-in. Keep keys in an untracked `.env`.

| Variable | Needed for |
|---|---|
| `FINDER_ALLOW_NETWORK=1` | Any remote call (Hugging Face, Gemini/Voyage, SEC EDGAR, weight downloads) |
| `HF_TOKEN` | `download` / `verify-data`: FinDER is gated, so use a token for an account that accepted its terms (or `hf auth login`) |
| `GEMINI_API_KEY` | `gemini-embedding-2`, the `llm_primary` filter, Phase 2 generation and the Phase 2 judge |
| `VOYAGE_API_KEY` | `voyage-4-large` |
| `SEC_USER_AGENT` | Optional EDGAR lookup, e.g. `"Your Name you@example.com"` |

> **uv caveats**
> - `uv sync` is exact, so repeat every extra on each sync.
> - Extras resolve together; declare any conflict under `[tool.uv] conflicts`.
> - `uv sync --offline` installs from the cache; `FINDER_ALLOW_NETWORK` doesn't gate uv.
>
> **Lockfile intentionally deferred.** The local `uv.lock` is gitignored; don't force-add it. To adopt one, drop the ignore entry, commit the output of `uv lock`, and switch CI and the [Dockerfile](Dockerfile) to `uv sync --locked`.

### Dataset provenance

A run is reportable only if its corpus is tied, by hash, to one commit of `Linq-AI-Research/FinDER`. The chain:
1. `dataset.revision` in [configs/base.yaml](configs/base.yaml) holds a full 40-character commit SHA. A branch (`main`), tag or short SHA is rejected.
2. `download` (fetch at that commit) or `verify-data` (check files already on disk) writes `data/raw/download_manifest.json` only if, at that commit:
   - the local `10-k.zip` SHA-256 equals the upstream SHA-256 (Hub LFS metadata), and
   - the local QA records hash equals the upstream `train` split's hash. This is a canonical per-record hash, so JSONL formatting doesn't matter, but a CSV or Parquet re-export with changed types fails.

   A failed check writes nothing.
3. `prepare` copies that record into `corpus_manifest.json` (`dataset_revision`, `provenance`) only if the files it parses are byte-identical to the verified ones. Otherwise `dataset_revision` is `null`. The configured revision is never copied in unchecked.
4. `evaluate` requires `dataset.revision` == `dataset_revision` == `provenance.revision`, with matching repo, split and hashes. A corpus manifest is required: a pinned SHA alone isn't enough.

**Get the SHA**:
- **Web:** on the dataset page, open *Files and versions → History* and copy the full commit hash.
- **CLI** (with `HF_TOKEN` set):

  ```bash
  uv run python -c "from huggingface_hub import HfApi; print(HfApi().dataset_info('Linq-AI-Research/FinDER').sha)"
  ```

If you already have data, verify it against the commit you believe it came from. If the check fails, try older commits from *History*, or re-download.

```bash
uv sync --extra dev --extra api --extra data
export HF_TOKEN=hf_...; export FINDER_ALLOW_NETWORK=1      # PowerShell: $env:HF_TOKEN="hf_..."; $env:FINDER_ALLOW_NETWORK="1"
# set dataset.revision: <sha> in configs/base.yaml, then either
uv run finder-lab verify-data --config configs/base.yaml   # existing data/raw files; stamps an existing corpus_manifest.json if its hashes match
uv run finder-lab download    --config configs/base.yaml   # or: fresh download at the pinned commit (replaces data/raw files)
uv run finder-lab inspect-data --config configs/base.yaml  # download_checks.verified_revision == <sha>; dataset_reportability.reasons == [] after prepare
```

**What to rebuild:**

| Outcome | Rebuild |
|---|---|
| `verify-data` stamps the existing corpus (`corpus_manifest.stamped: true`) | Nothing. `filings.jsonl`, `gold.jsonl`, `splits.json`, chunks and indexes are reused because `corpus_hash` is unchanged. Re-run `tune`/`evaluate` to get reportable runs. |
| Raw files verified, but the corpus was prepared from other bytes | `prepare` → `chunk` → `index` → `tune`/`evaluate`. |
| Fresh `download` | `prepare` → `chunk` → `index` → `tune`/`evaluate`. |

Notes:
- Don't `split --force` unless the query IDs changed. `splits.json` is immutable, and `prepare` never touches it.
- Replaced manifests are kept once as `*.pre-verify.json`.
- Old runs keep their non-reportable `summary.json`.
- Pinning changes `config_hash`, so new run IDs differ.
- Confirm `"reportable": true` and `"non_reportable_reasons": []` in `artifacts/runs/<run_id>/summary.json` (and `results/<run_id>.json`). Runs with offline stand-in backends stay non-reportable regardless.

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

Stages 0–6 haven't been run yet: they need network access, model weights and a pinned `dataset.revision`. Before a paid Phase 2 run:
- re-check the `generation.pricing` rates against the source and update the check date;
- confirm that both models are available to your key.

After the runs:
- validate the judge on a human-reviewed `dev` sample ([protocol](docs/Generation_Evaluation.md#8-limitations-and-human-validation));
- commit a `uv.lock` and validate the Docker image;
- port the bounded workflow to LangGraph.

Unverified YAML assumptions: SPLADE checkpoint `naver/splade-v3`; dimensions 3072 (`gemini-embedding-2`) and 1024 (`voyage-4-large`); availability of generator `gemini-3.5-flash-lite` and judge `gemini-3.1-flash-lite`; Gemini's handling of thinking tokens within `max_output_tokens`; Gemini's acceptance of the judge `response_json_schema`; the ZIP member naming regex.

## License

FinDER is CC BY-NC 4.0. Data never enters Git (see [.gitignore](.gitignore)).
