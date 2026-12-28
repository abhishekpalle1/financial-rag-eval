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

All tuning and selection happens on **dev**. `evaluate --split test` is refused until the config has `frozen: true`.

```bash
uv run finder-lab download --config configs/base.yaml          # deferred: needs network and a pinned revision
uv run finder-lab prepare  --config configs/base.yaml
uv run finder-lab split    --config configs/base.yaml

# Stage 1: chunking (dev)
uv run finder-lab chunk    --config configs/chunking/layout_hybrid.yaml
uv run finder-lab index    --config configs/chunking/layout_hybrid.yaml
uv run finder-lab evaluate --config configs/chunking/layout_hybrid.yaml --split dev
#   ...and the same for configs/chunking/fixed_512.yaml, then compare.

# Stage 2: E1-E7 ladder on the frozen chunks
uv run finder-lab tune     --config configs/retrieval/e5_tuned.yaml        # copy `overrides` into e5_tuned.yaml
uv run finder-lab evaluate --config configs/retrieval/e1_bm25.yaml --split dev   # ... e2 ... e7
uv run finder-lab compare  --a artifacts/runs/<E3> --b artifacts/runs/<E5>
uv run finder-lab report   --table ladder --runs artifacts/runs/<E1> ... --out results/table1_ladder.md

# Stage 3: filter ablation (configs/filters/*) and Stage 4: embeddings (configs/embeddings/*)
uv run finder-lab report   --table filters    --runs ...
uv run finder-lab report   --table embeddings --runs ...

# Freeze: copy the winners into configs/phase1_frozen.yaml, set `frozen: true`, then evaluate on test.

# Phase 2
uv run finder-lab evaluate --config configs/generation/rag_baseline.yaml --phase 2 --split dev
uv run finder-lab serve    --config configs/generation/rag_baseline.yaml --port 8000
```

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

