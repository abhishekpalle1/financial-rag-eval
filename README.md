# finder-rag

Reproducible financial retrieval and grounded generation on the
[FinDER](https://huggingface.co/datasets/Linq-AI-Research/FinDER) benchmark (arXiv:2504.15800).
The engineering reference is [docs/FinDER_Retrieval_Spec.md](docs/FinDER_Retrieval_Spec.md).

- **Phase 1, retrieval research.** Evidence mapping, Stage 1 chunking, the Stage 2 E1–E7 ladder, the Stage 3 metadata-filter ablation and the Stage 4 embedding comparison. Phase 1 makes no LLM answer-generation calls.
- **Phase 2, grounded generation.** The frozen Phase 1 retriever feeds a citation-enforcing generator. It adds numeric checks, an optional bounded workflow and a FastAPI `POST /query` service.

> **Status: no experiment has been run.** The `results/` directory has no numbers. Only cite runs whose `summary.json` has `"reportable": true`.

## Setup (uv)

The project is managed with [uv](https://docs.astral.sh/uv/). Python 3.11+ is required (`requires-python` in [pyproject.toml](pyproject.toml)); `uv venv` picks a compatible interpreter.

```bash
uv venv                                   # creates .venv/ (ignored by Git)
uv sync --extra dev --extra api           # tests, dry-runs and the offline smoke flow
uv run python -m pytest                   # offline unit, integration and end-to-end CLI tests
uv run finder-lab --help                  # console script from [project.scripts]
uv run ruff check src tests               # lint (line length 100)
```

For real backends, list every extra you need in one `uv sync`, for example `uv sync --extra dev --extra api --extra data --extra retrieval --extra llm`, or use `--all-extras`.

| Extra | Contents |
|---|---|
| `dev`, `api` | Enough for the tests, dry-runs and the offline smoke flow |
| `retrieval` | bm25s, FAISS, Sentence Transformers, FlagEmbedding (bge-m3, SPLADE, rerankers) |
| `data` | Hugging Face `datasets` / `huggingface_hub` for the download step |
| `llm` | Gemini and Voyage SDKs |
| `ragas`, `graph` | Optional RAGAS judge and LangGraph workflow |

The core install needs only `numpy`, `pydantic` and `PyYAML`. Every heavy or remote backend is lazy-imported, so the test suite runs fully offline.

Things to know about uv here:
- `uv sync` is exact: it removes packages from extras you didn't list, so repeat every extra on each sync. `uv run` doesn't remove anything; it keeps what the last sync installed.
- uv resolves all extras together, even when you install only some. A conflict inside any extra blocks every `uv sync`; if that happens, declare it under `[tool.uv] conflicts` in `pyproject.toml`. No `[tool.uv]` settings are needed today.
- `FINDER_ALLOW_NETWORK` gates the application only. `uv sync` contacts PyPI itself; add `--offline` to install from the local uv cache only.

### Lockfile: intentionally deferred

No `uv.lock` is committed yet, so `uv` resolves from `pyproject.toml` and versions can drift between machines.
- `uv sync` and `uv run` still write a local `uv.lock` (uv has no option to skip it). [.gitignore](.gitignore) excludes it; don't force-add it.
- To adopt a lock once the backend versions are settled (spec section 3):
  1. Remove `uv.lock` from `.gitignore`.
  2. Run `uv lock` and commit the result.
  3. Switch CI and the [Dockerfile](Dockerfile) to `uv sync --locked`.

## Network and credentials

The application never reaches the network unless you allow it explicitly (installing packages with `uv sync` is separate; see above).

| Variable | Needed for |
|---|---|
| `FINDER_ALLOW_NETWORK=1` | Any remote call: Hugging Face download, Gemini or Voyage APIs, SEC EDGAR, first-time model weight downloads |
| `GEMINI_API_KEY` | `gemini-embedding-2`, the `llm_primary` filter extractor and Phase 2 generation |
| `VOYAGE_API_KEY` | `voyage-4-large` embeddings |
| `SEC_USER_AGENT` | Optional EDGAR ticker/CIK lookup, e.g. `"Your Name you@example.com"` |

If a gated component runs without its variable, it raises `NetworkDisabledError` and the CLI exits with code 2. Keep credentials in an untracked `.env` file.

## CLI

Run commands through uv (`uv run finder-lab ...`) so they use the project environment. Every command takes:
- `--config <yaml>`: configs can chain with `extends:`.
- Repeatable `-o key.path=value` overrides.
- `--dry-run`: prints the resolved plan with no side effects.

| Command | Purpose |
|---|---|
| `download` | Fetches the pinned FinDER revision and `10-k.zip` into `data/raw/`. Network-gated. |
| `inspect-data` | Validates the QA records and archive, and re-checks the manifest checksums. |
| `prepare` | Parses filings, maps evidence spans (exact, then fuzzy; ambiguous and unmapped are flagged) and writes the corpus manifest. |
| `split` | Builds the grouped, deduplicated dev/test split (~70/30). It's immutable; use `--force` to rebuild. |
| `chunk` | Runs a Stage 1 chunker (`fixed`, `layout_hybrid`) and writes chunk manifests. |
| `index` | Builds aligned BM25, dense and sparse indexes over one chunk-ID list. |
| `tune` | Runs the E5 dev-only grid over BM25 `k1`, `b` and the fusion weight. |
| `evaluate` | `--phase 1` evaluates retrieval; `--phase 2` evaluates generation. `--split dev\|test`. |
| `compare` | Paired permutation test with 95% CIs, plus fixed and regressed query diffs. |
| `report` | Renders spec Tables 1–3 (`ladder`, `filters`, `embeddings`) from run summaries. |
| `serve` | Runs the FastAPI service: `GET /health`, `POST /query`. |

Run outputs go to `artifacts/runs/<run_id>/`. That directory holds `summary.json`, `run.json`, `config.json`, `per_query.jsonl`, `failures.jsonl` and `failure_audit_sample.jsonl`. A compact Markdown summary is also written to `results/`.

### Offline smoke flow

[configs/smoke/fixture.yaml](configs/smoke/fixture.yaml) swaps every heavy backend for a deterministic stand-in:
- hashing dense encoder
- lexical-TF sparse encoder
- token-overlap reranker
- rule-based filter extractor
- extractive "LLM"

Use it with a small FinDER-shaped corpus under `artifacts/smoke/raw/`; [tests/fixtures/](tests/fixtures) has an example. Smoke runs are always written with `"reportable": false`.

### Experiment order (spec section 6)

All tuning and selection happens on **dev**. `tune --split test` and `evaluate --split test` exit with code 2 (`LeakageError`) until the config has `frozen: true`. Each step below lists its inputs, commands, outputs and the gate to pass before moving on.
- `<run_id>` is `<UTC timestamp>_<run_name slug>_<config_hash[:8]>`; `<E3>` and similar placeholders stand for that run's `run_id`.
- Chunks go to `artifacts/chunks/<strategy>/`, and indexes go to `artifacts/indexes/<strategy>/<strategy>__<text_field>/` (`chunking.max_filings: N` appends `__first<N>` to `<strategy>`).
- Every `evaluate` writes `artifacts/runs/<run_id>/` (see [CLI](#cli)) plus `results/<run_id>.md`.

#### Phase 1 — Retrieval research

##### Stage 0 (Prep): Data acquisition & corpus prep

**0a: `download`**
- **Inputs:**
  - [configs/base.yaml](configs/base.yaml) with `dataset.revision` pinned to a commit SHA.
  - `FINDER_ALLOW_NETWORK=1` and the `data` extra.
- **Command(s):** `FINDER_ALLOW_NETWORK=1 uv run finder-lab download --config configs/base.yaml`
- **Outputs:** `data/raw/finder_qa.jsonl`, `data/raw/10-k.zip` and `data/raw/download_manifest.json`.
- **Gate / check:** The command refuses an unpinned revision. `--allow-unpinned` exists, but every run built on that data is `"reportable": false`.

**0b: `inspect-data`**
- **Inputs:** the 0a raw files and `dataset.member_pattern`.
- **Command(s):** `uv run finder-lab inspect-data --config configs/base.yaml`
- **Outputs:** a JSON report on stdout (nothing is written to disk):
  - `qa`: `n_records`, `duplicate_ids`, `missing_required`, `n_quantitative`.
  - `archive`: `archive_sha256`, `n_members`, `suffix_counts`, `n_with_ticker`, `n_with_year`, `sample_members`.
  - `manifest_checks`, but only once 0c has run.
- **Gate / check:**
  - `duplicate_ids` is 0 and `missing_required` is empty.
  - `n_with_ticker` and `n_with_year` cover the filings, which confirms `dataset.member_pattern` against the real member names.
  - After 0c, re-run this step and confirm `archive_sha256_ok` and `qa_sha256_ok` are `true`.

**0c: `prepare`**
- **Inputs:**
  - The 0a raw files.
  - Optionally, reviewed fuzzy mappings in `data/processed/mapping_reviews.jsonl`.
- **Command(s):** `uv run finder-lab prepare --config configs/base.yaml`. Add `--limit-filings N` for a quick subset.
- **Outputs:** in `data/processed/`:
  - `filings.jsonl`, `queries.jsonl`, `gold.jsonl` and `answers.jsonl`.
  - `corpus_manifest.json`.
  - `mapping_report.json`, with counts for the exact, fuzzy, ambiguous and unmapped statuses.
  - `mapping_audit_sample.jsonl`.
- **Gate / check:**
  - Review `mapping_report.json` and spot-check the audit sample. Unmapped and ambiguous evidence is excluded from qrels, never scored as irrelevant.
  - The corpus manifest must record the pinned `dataset.revision`; a mismatch makes every later run non-reportable.

**0d: `split`**
- **Inputs:** `queries.jsonl` and `gold.jsonl` from 0c, plus `split.seed` (42) and `split.dev_fraction` (0.7).
- **Command(s):** `uv run finder-lab split --config configs/base.yaml`
- **Outputs:** `data/processed/splits.json` (dev and test query IDs, `n_groups`, `split_hash`).
- **Gate / check:**
  - The split is immutable: re-running exits with code 2 unless you pass `--force`.
  - Never rebuild it after recording results. A new `split_hash` makes earlier runs incomparable.

##### Stage 1 (Chunking, `dev`)

- **Inputs:**
  - The Stage 0 outputs.
  - [configs/chunking/layout_hybrid.yaml](configs/chunking/layout_hybrid.yaml) and [configs/chunking/fixed_512.yaml](configs/chunking/fixed_512.yaml), which use the default `BAAI/bge-m3` embedder.
  - The `retrieval` extra.
- **Command(s):**
  ```bash
  for c in layout_hybrid fixed_512; do
    uv run finder-lab chunk    --config configs/chunking/$c.yaml
    uv run finder-lab index    --config configs/chunking/$c.yaml
    uv run finder-lab evaluate --config configs/chunking/$c.yaml --split dev
  done
  uv run finder-lab compare --a artifacts/runs/<fixed_512> --b artifacts/runs/<layout_hybrid> \
    --metrics cov@10 allev@10 hit@10 recall@10 ndcg@10
  ```
- **Outputs:**
  - `artifacts/chunks/{layout_hybrid,fixed}/` (`chunks.jsonl`, plus `manifest.json` with `chunk_manifest_hash` and the length stats).
  - BM25 and dense indexes.
  - Two run directories.
  - `<b_run_dir>/compare_vs_<a_run_id>.json` and `results/compare_<b>_vs_<a>.md`.
- **Gate / check:**
  - Both runs are `"reportable": true` and share the same `corpus_hash` and `split_hash`.
  - Decide mainly on `Cov@10`, `AllEv@10` and `Hit@10`, because chunk-level recall and precision depend on chunk size.
  - Freeze the winner: Stage 2–4 configs extend `base.yaml` (`layout_hybrid`, `enriched_text`). If `fixed` wins, change `chunking` and `index.text_field` there.

##### Stage 2 (Retrieval ladder, `dev`)

- **Inputs:**
  - The frozen Stage 1 chunks and `configs/retrieval/e1_bm25.yaml` … `e7_reranked.yaml`.
  - One filter regime for every rung (`filter.mode: deterministic` in `base.yaml`).
- **Command(s):**
  ```bash
  uv run finder-lab index --config configs/retrieval/e6_splade_dense.yaml   # adds SPLADE to the shared index
  uv run finder-lab tune  --config configs/retrieval/e5_tuned.yaml --split dev
  #   copy `overrides` from tuning.json into e5_tuned.yaml (or pass them with -o)
  #   point e7_reranked.yaml `components`/`fusion` at the best of E1–E6
  for c in e1_bm25 e2_dense e3_hybrid_rrf e4_splade e5_tuned e6_splade_dense e7_reranked; do
    uv run finder-lab evaluate --config configs/retrieval/$c.yaml --split dev
  done
  uv run finder-lab compare --a artifacts/runs/<E3> --b artifacts/runs/<E5>   # repeat for each rung vs E3
  uv run finder-lab report  --table ladder --runs artifacts/runs/<E1> artifacts/runs/<E2> \
    artifacts/runs/<E3> artifacts/runs/<E4> artifacts/runs/<E5> artifacts/runs/<E6> artifacts/runs/<E7> \
    --out results/table1_ladder.md
  ```
- **Outputs:**
  - `artifacts/runs/<run_id>_tuning/tuning.json`, with `best` and `overrides` for `index.bm25.k1`, `index.bm25.b` and the fusion weights.
  - Seven run directories.
  - The compare files against E3.
  - `results/table1_ladder.md`.
- **Gate / check:**
  - All seven runs are `"reportable": true`.
  - Significance is anchored to E3 (paired p-value and 95% CI).
  - The tuning objective (`ndcg@10`) was fit on dev only.
  - The winning rung is chosen before Stage 3.

##### Stage 3 (Filter ablation, `dev`)

- **Inputs:**
  - `configs/filters/{text_only,deterministic,llm_primary}.yaml`. They extend `e7_reranked.yaml`; repoint `extends:` if another rung wins.
  - `llm_primary` also needs the `llm` extra, `FINDER_ALLOW_NETWORK=1` and `GEMINI_API_KEY`.
- **Command(s):**
  ```bash
  uv run finder-lab index --config configs/filters/text_only.yaml   # builds the <strategy>__text index
  for c in text_only deterministic llm_primary; do
    uv run finder-lab evaluate --config configs/filters/$c.yaml --split dev
  done
  uv run finder-lab report --table filters --runs artifacts/runs/<text_only> \
    artifacts/runs/<deterministic> artifacts/runs/<llm_primary> --out results/table2_filters.md
  ```
- **Outputs:**
  - Three run directories. Their summaries include `fallback_rate`, `filter_applied_rate`, `recall_cliff_rate` and the filter latency.
  - `results/table2_filters.md`.
- **Gate / check:**
  - All three runs are `"reportable": true`.
  - Review `Recall-Cliff %` and `Fallback %`.
  - If the arms reverse rank, spot-check parity on E3 and E5 (spec section 6).
  - Pick the filter regime for Stage 4.

##### Stage 4 (Embeddings, `dev`)

- **Inputs:**
  - `configs/embeddings/*.yaml` on the frozen chunks.
  - These configs extend `base.yaml`. If Stage 3 picked another regime, pass `-o filter.mode=<mode>`.
  - `gemini_embedding_2` needs `GEMINI_API_KEY`; `voyage_4_large` needs `VOYAGE_API_KEY`. Both also need the `llm` extra and `FINDER_ALLOW_NETWORK=1`.
- **Command(s):**
  ```bash
  for c in bge_m3_dense bge_m3_dense_sparse gemini_embedding_2 voyage_4_large; do
    uv run finder-lab index    --config configs/embeddings/$c.yaml
    uv run finder-lab evaluate --config configs/embeddings/$c.yaml --split dev
  done
  uv run finder-lab report --table embeddings --runs artifacts/runs/<voyage_4_large> \
    artifacts/runs/<bge_m3_dense> artifacts/runs/<bge_m3_dense_sparse> artifacts/runs/<gemini_embedding_2> \
    --out results/table3_embeddings.md
  ```
- **Outputs:**
  - The extra dense and sparse components in the shared index. Their manifests record `truncation_rate`.
  - Four run directories.
  - `results/table3_embeddings.md`.
- **Gate / check:**
  - All four runs are `"reportable": true`.
  - Check `Truncation %` before attributing a difference to the model.
  - Pick the embedder.

##### Stage 5 (Freeze & test)

- **Inputs:**
  - The Stage 1–4 winners, copied into [configs/phase1_frozen.yaml](configs/phase1_frozen.yaml): `extends`, chunking, rung, filter mode and embedder.
  - Set `frozen: true` in that file.
  - Build its index first if the winners need a new one.
- **Command(s):** `uv run finder-lab evaluate --config configs/phase1_frozen.yaml --split test`
- **Outputs:** one test-split run directory and `results/<run_id>.md`.
- **Gate / check:**
  - The run is `"reportable": true` with `split: test`.
  - No setting changes after viewing test results; any change sends you back to dev.

#### Phase 2 — Grounded generation & serving

##### Stage 6 (Generation eval & serve)

- **Inputs:**
  - [configs/generation/rag_baseline.yaml](configs/generation/rag_baseline.yaml), which extends the frozen Phase 1 config. Choose `workflow: single_pass` or `bounded`, and set `ragas_enabled`.
  - The `api`, `retrieval` and `llm` extras.
  - `FINDER_ALLOW_NETWORK=1` and `GEMINI_API_KEY`.
- **Command(s):**
  ```bash
  uv run finder-lab evaluate --config configs/generation/rag_baseline.yaml --phase 2 --split dev
  uv run finder-lab evaluate --config configs/generation/rag_baseline.yaml --phase 2 --split test   # needs frozen: true
  uv run finder-lab serve    --config configs/generation/rag_baseline.yaml --port 8000
  ```
  Optionally, validate the image with the `docker build` / `docker run` commands in [Container (Phase 2)](#container-phase-2).
- **Outputs:**
  - Phase 2 run directories (`summary.json`, `run.json`, `config.json`, `per_query.jsonl`, `failures.jsonl`) and `results/<run_id>.md`.
  - A running `POST /query` service.
- **Gate / check:**
  - Both runs are `"reportable": true`; the `offline_extractive` generator is never reportable.
  - `GET /health` responds, and `POST /query` returns cited answers or abstains with `abstained: true`, never a 500.
  - Test runs require `frozen: true`.

### API

```bash
curl -s localhost:8000/query -H 'content-type: application/json' \
  -d '{"query": "What was Apple revenue in fiscal 2023?", "ticker_hint": "AAPL", "fiscal_year_hint": 2023, "top_k": 5}'
```

The response has this shape: `{answer, citations[{chunk_id, filing_id, ticker, fiscal_year, section, start, end, text}], abstained, confidence, latency_ms}`.
- Each request is logged as structured JSON and echoes an `x-request-id` header.
- If the LLM times out, the service returns retrieved excerpts with `abstained: true` instead of an error.
- Invalid input returns 422.

### Container (Phase 2)

The [Dockerfile](Dockerfile) installs the project with `uv sync` and **needs no `uv.lock`**: dependencies resolve from `pyproject.toml` at build time, so images aren't reproducible until a lockfile is adopted.
- The default `EXTRAS` (`api retrieval llm`) covers [configs/generation/rag_baseline.yaml](configs/generation/rag_baseline.yaml).
- `--build-arg EXTRAS=api` builds a small image for configs that use only the offline stand-ins.
- Indexes and model weights aren't baked in; mount them at run time.

```bash
docker build -t finder-rag .
docker run -p 8000:8000 \
  -v "$PWD/artifacts:/app/artifacts:ro" \
  -v finder-hf-cache:/home/app/.cache/huggingface \
  -e FINDER_ALLOW_NETWORK=1 -e GEMINI_API_KEY \
  finder-rag
```

The container runs `finder-lab serve --config configs/generation/rag_baseline.yaml --host 0.0.0.0 --port 8000`; override the command to serve another config.

## Metrics & Definitions

This section lists only metrics implemented in [src/finder_lab/](src/finder_lab) or named in the spec (section 8 and the Phase 2 evaluation section).
- **Phase 1 retrieval metrics** (`evaluation/metrics.py`):
  - They use chunk-level binary relevance. R is the set of chunks that overlap a query's evaluable gold evidence spans; a chunk counts as overlapping at `min_overlap_chars` (20).
  - Scores are averaged per query.
  - Recall, Hit, MAP, Cov and AllEv are computed at k ∈ {5, 10, 20, 50}.
  - Each Phase 1 metric is reported for the `all`, `qualitative` and `quantitative` slices (quantitative means `reasoning == true`).
- **Phase 2 rates** (`generation/answer_eval.py`) are means over each metric's eligible queries.

| Metric | Phase | Definition / Formula | What higher/lower means | Notes |
|---|---|---|---|---|
| Recall@k | 1 | (relevant chunks in top k) / (number of relevant chunks R) | Higher: more of the gold chunks are retrieved | Depends on chunk size; compare Stage 1 on Cov, AllEv and Hit instead. |
| Precision@k | 1 | (relevant chunks in top k) / k | Higher: less noise in the top k | Only for k ≤ 20. |
| nDCG@k | 1 | Binary-gain DCG@k / ideal DCG over min(R, k) | Higher: relevant chunks rank earlier | Only for k ≤ 10. `ndcg@10` is the E5 tuning objective. |
| MRR@10 | 1 | 1 / rank of the first relevant chunk in the top 10, else 0 | Higher: the first hit ranks earlier | |
| Hit@k | 1 | 1 if any relevant chunk is in the top k, else 0 | Higher: fewer total misses | |
| MAP@k | 1 | Σ Precision@i · rel(i) for i ≤ k, divided by min(R, k) | Higher: better ranking of all relevant chunks | |
| Cov@k (evidence coverage) | 1 | Share of evaluable evidence items with ≥ 1 relevant chunk in the top k | Higher: more evidence items found | Insensitive to chunk size. |
| AllEv@k (all-evidence rate) | 1 | 1 if every evaluable evidence item is covered in the top k, else 0 | Higher: complete evidence for multi-hop queries | `allev@10 < 1` marks a retrieval failure. |
| Qrels coverage | 1, 2 | `n_evaluable_queries`, `n_excluded_queries`, `n_evidence_excluded`, `excluded_by_reason` | Lower exclusion: more queries in the denominators | Covers unmapped, unreviewed-fuzzy, ambiguous, `filing_not_indexed` and `no_overlapping_chunk` evidence. Excluded evidence is reported, never scored as irrelevant. |
| Fallback % (`fallback_rate`) | 1 | Share of queries where the zero-hit filter fallback triggered | Lower: filters rarely over-constrain | Stage 2 and 3 tables. |
| Filter-applied rate (`filter_applied_rate`) | 1 | Share of queries where a metadata filter was applied | Context only, not a quality score | |
| Recall-Cliff % (`recall_cliff_rate`) | 1 | Share of queries where a hard filter (no fallback) masked out a relevant chunk | Lower: fewer gold filings dropped by the filter | Stage 3 table. |
| Truncation % (`truncation_rate`) | 1 | Share of indexed texts longer than the encoder's `max_tokens` | Lower: less text cut before embedding | Recorded in the index manifest; Stage 4 table. |
| Latency p50 / p95 (`latency_ms`) | 1, 2 | Percentiles of per-query time. Phase 1: `total`, `filter`, `retrieve`, `rerank`. Phase 2: `POST /query` service total | Lower: faster | Phase 1 `filter` is the spec's filter-extraction overhead. Tables show p95. |
| Δ (delta) | 1 | mean(B) − mean(A) over queries paired between runs A and B | Sign shows the direction of change | `compare` reports `mean_a`, `mean_b` and `n_paired`. Anchor to E3. |
| Paired permutation p-value | 1 | Two-sided sign-flip test on the paired differences: (count of \|Δ\*\| ≥ \|Δ\| + 1) / (permutations + 1) | Lower: stronger evidence that the difference is real | Default `--permutations 10000`. |
| 95% CI | 1 | Bootstrap percentile interval of the mean paired difference | An interval that excludes 0 indicates a significant change | Reported next to the p-value. |
| Fixed / regressed / persistent misses | 1, 2 | Query sets that pass or fail the failure metric (`allev@10`) in A versus B | More fixed and fewer regressed is better | Part of the `compare` diff. |
| Failure tags (`failure_tags`) | 1, 2 | Counts of one primary tag per failed query, by precedence: `MAPPING_ERROR` → `FILTER_CLIFF` → `CHUNKING_MISS` → `RETRIEVAL_MISS` → `RERANKER_DROP` → `CONTEXT_TRUNCATION` → `GENERATION_FAITHFULNESS` → `NUMERIC_REASONING_FAIL` → `ABSTENTION_ERROR` | Lower counts are better | `CHUNKING_MISS` means the best single-chunk coverage is below 0.5. A stratified sample is written to `failure_audit_sample.jsonl`. |
| Numeric pass rate (`numeric_pass_rate`) | 2 | Share of checked answers whose last number matches the last gold number within `rel_tol` 0.01 (or `abs_tol`), allowing unit-scale variants | Higher: more correct figures | Checked only on quantitative, non-abstained answers with a numeric gold answer (`n_numeric_checked`). |
| Citation precision | 2 | Valid cited `[Ref n]` that contain a gold-relevant chunk / cited refs | Higher: citations point at gold evidence | Answered queries only. A ref that isn't in the context is invalid. |
| Citation recall | 2 | Gold evidence items supported by ≥ 1 cited ref / evaluable evidence items | Higher: citations cover the gold evidence | Answered queries only. |
| Mis-citation rate (`miscitation_rate`) | 2 | (cited refs − relevant cited refs) / cited refs | Lower is better | Invalid `[Ref n]` count as mis-citations. |
| Ungrounded extrapolation rate | 2 | Share of answered queries with any number not supported by the cited context | Lower: fewer invented figures | Unsupported numbers also lower `confidence`. |
| Abstention rate | 2 | Share of queries that abstained | Context only; read with the two rows below | Insufficient evidence, refusals and LLM timeouts or errors all abstain or degrade (never a 500). |
| Abstention accuracy | 2 | Share of queries where `abstained == (no gold evidence in context)` | Higher: abstains exactly when evidence is missing | Excludes LLM-error queries. |
| False-abstention rate | 2 | Share of queries that abstained even though gold evidence was in the context | Lower is better | |
| Context evidence recall | 2 | Share of gold evidence items present in the generation context | Higher: the generator saw the evidence | Joins retrieval misses with Phase 2 failures. |
| Timeouts / rate-limited / LLM errors / retrieval fallbacks | 2 | Counts of each event over the run | Lower is better | The spec's timeout and fallback counts. |
| Confidence | 2 | 0.5 · (share of sentences with a citation) + 0.5 · (share of answer numbers grounded in cited text); 0 when abstaining | Higher: better-grounded answer | Returned per response by `POST /query`; not aggregated. |
| RAGAS Context Recall, Faithfulness, Answer Correctness | 2 | RAGAS judge scores | Higher is better | Planned and optional: `ragas_enabled: false` by default, and needs the `ragas` extra plus a judge LLM. |
| Index / reranker memory footprint | 1 | Spec diagnostic for Stages 3–4 | Lower: cheaper to serve | Planned; only `index.disk_bytes` is recorded today. |

## Experiment Results (Planned)

> **Status: not yet run — populate only from summary.json with "reportable": true**

Every cell is `—` until a matching run exists; copy values only from `artifacts/runs/<run_id>/summary.json`. Tables 1–3 are generated, not hand-edited:

```bash
uv run finder-lab report --table ladder     --runs artifacts/runs/<E1> artifacts/runs/<E2> artifacts/runs/<E3> artifacts/runs/<E4> artifacts/runs/<E5> artifacts/runs/<E6> artifacts/runs/<E7> --out results/table1_ladder.md
uv run finder-lab report --table filters    --runs artifacts/runs/<text_only> artifacts/runs/<deterministic> artifacts/runs/<llm_primary> --out results/table2_filters.md
uv run finder-lab report --table embeddings --runs artifacts/runs/<voyage_4_large> artifacts/runs/<bge_m3_dense> artifacts/runs/<bge_m3_dense_sparse> artifacts/runs/<gemini_embedding_2> --out results/table3_embeddings.md
```

Add `--slice qualitative` or `--slice quantitative` for the per-slice versions.

### Stage 1: Chunking comparison (`dev`)

| Chunking | Cov@10 | AllEv@10 | Hit@10 | R@10 | nDCG@10 | MRR@10 | p95 ms | run_id | reportable |
|---|---|---|---|---|---|---|---|---|---|
| `layout_hybrid` | — | — | — | — | — | — | — | — | — |
| `fixed_512` | — | — | — | — | — | — | — | — | — |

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

- Every run records:
  - `config_hash`, `corpus_hash`, `split_hash`
  - model revisions and hardware
  - its timestamp
- A run is flagged `reportable: false` in these cases:
  - Any offline stand-in component is active.
  - The dataset revision isn't pinned.
  - The prepared corpus came from a different revision than the config pins.
- Indexes refuse to load if their chunk-ID lists disagree (`IndexAlignmentError`).
- Failed evidence mapping is never treated as "irrelevant". Unmapped and ambiguous references are reported separately in qrels.

## Deferred steps (need network, weights or decisions)

1. Pin `dataset.revision` in [configs/base.yaml](configs/base.yaml), then run `download` with network enabled.
2. Confirm `dataset.member_pattern` against the real `10-k.zip` member names. `inspect-data` reports `n_with_ticker`, `n_with_year` and sample member names.
3. Install the `retrieval`/`llm` extras (`uv sync --extra ...`) and fetch model weights, then adopt a committed `uv.lock` (see "Lockfile: intentionally deferred").
4. Run Stages 1–4 on dev, fill in [configs/phase1_frozen.yaml](configs/phase1_frozen.yaml) and set `frozen: true`.
5. Phase 2 work:
   - test-split evaluation
   - building and validating the Docker image against the frozen configuration
   - the optional RAGAS judge (`ragas_enabled`)
   - a LangGraph port of the bounded workflow

### Configuration assumptions to verify

- SPLADE checkpoint: `naver/splade-v3`.
- Embedding dimensions: `gemini-embedding-2` is 3072 and `voyage-4-large` is 1024.
- Generation model: `gemini-3.5-flash`.
- The ZIP member naming regex.

Change these in YAML, not in code.

## License

FinDER is released under CC BY-NC 4.0. Data never enters Git (see [.gitignore](.gitignore)).

