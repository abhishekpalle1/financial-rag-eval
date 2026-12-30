# Implementation guide for GitHub Copilot (V4)

Build a reproducible financial retrieval and grounded generation system on the FinDER benchmark. This specification serves as the definitive engineering reference and Copilot implementation manual for applied AI and ML engineering candidates.

The system is organized into a strict two-phase architecture separated by a freeze gate:

- **Phase 1 — Retrieval Research & Selection:** Follow the unified four-stage retrieval experiment sequence detailed in Section 7 (Stage 1 Chunking Strategy Comparison evaluating 2 chunking strategies on dev, freeze chunking, Stage 2 Retrieval Ladder E1–E7 on the frozen corpus, Stage 3 Metadata Filter Ablation on the winning Stage 2 retriever, and Stage 4 Embedding Model Comparison evaluating `voyage-4-large`, `BAAI/bge-m3`, and `gemini-embedding-2` on the same frozen chunks) to select and freeze the winning retrieval system. Zero LLM answer-generation calls occur in Phase 1\.  
- **Phase 2 — Grounded Generation API:** Connect the frozen Phase 1 retrieval system to the cited-answer generator and FastAPI POST /query (with citations and abstention), and evaluate answers using RAGAS plus deterministic numeric tolerance checks.

The following candidate design choices will be tested and validated during Phase 1 experimentation (none are locked or logged yet):

- **Metadata Ingestion & Filter Extraction (Section 6):**  
  - **Deterministic ingestion metadata:** Extract ticker, cik, filing\_year, section, element\_type, plus optional metrics\_or\_topics without LLM calls.  
  - **Query-time metadata filter extraction (3-arm ablation):** Evaluate `text_only` (unfiltered control), `deterministic` (ticker/alias \+ 4-digit year lookup with zero-hit fallback), and `llm_primary` (structured-output Gemini 3.1 Flash-Lite, step-up Gemini 3.5 Flash-Lite, with confidence gating and unfiltered hybrid BM25 \+ dense RRF fallback).  
- **Retrieval Experiments (Section 7):**  
  - **Stage 1 — Chunking strategies:** Compare a fixed-token baseline (512 tokens, 64 overlap) against a layout-aware hybrid candidate (atomic Markdown/HTML tables within budget; overflow splits by row groups with repeated column headers and unit line; 512–1,024 token prose with 10–15% overlap; deterministic contextual header) before freezing chunk boundaries.  
  - **Stage 2 — Retrieval ladder (E1–E7):** Run BM25, dense, hybrid RRF, SPLADE, tuned hybrid, multi-hybrid, and cross-encoder reranking on the frozen chunks under one consistent default filter mode.  
  - **Stage 3 — Metadata filter ablation:** Run the 3-arm ablation (`text_only`, `deterministic`, `llm_primary`) on the winning Stage 2 retriever on `dev`, with a parity/rank-reversal guard against `E3`/`E5`.  
  - **Stage 4 — Embedding models:** Evaluate three core candidates (`voyage-4-large`, `BAAI/bge-m3`, and `gemini-embedding-2`) on the same frozen chunks while holding the Stage 3 header/filter regime constant.

No model has been trained and no scores have been measured. Treat all configurations below as starting hypotheses. Implement one stage at a time and record actual results.

---

# 1\. Scope and decisions

Use FinDER only. The public release contains 5,703 query–evidence–answer examples and a separate 10-k.zip filing archive. The paper describes filings from 490 companies. The dataset card lists CC BY-NC 4.0 and requests attribution. Review the terms before commercial use or redistribution. Download data locally and exclude it from Git.

Phase 1 is retrieval research with plain Python. Use explicit interfaces for BM25, dense, SPLADE, fusion, and reranking. Keep the evaluation runner independent of the retrievers. All Phase 1 retrieval configurations must be frozen before Phase 2 begins. Phase 2 adds a cited answer API. Use LangGraph only when implementing an iterative, stateful retrieval workflow. LangChain model integrations are optional. Neither is required for the baseline. Haystack is an alternative orchestration framework and is outside this implementation plan.

In scope are evidence mapping, controlled experiments, reproducibility, latency and resource measurements, and failure analysis. Model training and fine-tuning are outside the current scope.

**Candidate Phase 1 metadata & LLM policy (pending dev ablation):**

- **Core ingestion metadata is deterministic (no LLM required):** Extract ticker, cik, filing\_year, section, and element\_type from SEC EDGAR metadata/manifests and the layout parser's heading tree; keep metrics\_or\_topics optional.  
- **Contextual enrichment header:** Prepend a compact deterministic header (`[Ticker: ... | CIK: ... | FY: ... | Section: ... | Type: ...]`) to chunk text prior to embedding/BM25 indexing as part of the layout-aware hybrid baseline (keep LLM-generated prose summaries out of the frozen baseline; test only in optional offline batch ablations).  
- **Query-time filter extraction (3-arm ablation candidate):** Compare `text_only` (unfiltered control), `deterministic` (S\&P 500 ticker/alias \+ 4-digit fiscal year lookup), and `llm_primary` (structured-output **Gemini 3.1 Flash-Lite**; step-up option **Gemini 3.5 Flash-Lite** returning ticker, fiscal\_years, and confidence). Apply hard WHERE pre-filters only on high-confidence ticker (and unambiguous filing\_year); treat section and element\_type as soft boosts, and always fall back to unfiltered hybrid search on zero hits.  
- **Pure-text control remains available:** Retain a `text_only` config flag so you can still run un-prefixed, unfiltered ablations for direct comparison against prior runs.

---

# 2\. Repository layout

```
finder-retrieval-lab/
  .github/copilot-instructions.md
  docs/FinDER_Project_Spec.md
  src/finder_lab/
    ingestion/     # [Phase 1] download, parse, manifests, evidence mapping
    chunking/      # [Phase 1] fixed, layout-hybrid, chunk manifests
    indexing/      # [Phase 1] build/load inverted and vector indexes
    retrieval/     # [Phase 1] bm25, dense, splade, fusion, reranker, filter_extractor
    evaluation/    # [Phase 1 & 2] qrels, metrics, runner, paired and failure analysis
    generation/    # [Phase 2] prompts, citations, answer evaluation
    api/           # [Phase 2] FastAPI endpoints
    pipelines/     # [Phase 2 optional] LangGraph stateful retrieval workflow
    schemas.py     # shared typed records
    cli.py         # local commands
  configs/         # versioned experiment YAML
  tests/           # unit, integration and small synthetic fixtures
  data/            # local only, excluded from Git
  artifacts/       # indexes and manifests, excluded from Git
  results/         # small reports; raw runs excluded from Git
  pyproject.toml
  README.md
```

Use Python 3.11 or a compatible supported version, a project-local environment, and a lockfile. Start with pytest and a formatter/linter. Prefer bm25s for lexical search, Sentence Transformers for encoders and cross-encoders, FAISS for dense vectors, a SPLADE checkpoint with a sparse scoring index, and ir\_measures or pytrec\_eval for ranking metrics. Check package compatibility before pinning versions. Use FastAPI and Docker in Phase 2\. Avoid introducing infrastructure before a measured need.

---

# 3\. Dataset Overview and Schema

**FinDER** (*Financial Dataset for Question Answering and Evaluating Retrieval-Augmented Generation*, published by Linq-AI-Research on Hugging Face and arXiv) comprises **5,703** expert-annotated query–evidence–answer triplets anchored to Form 10-K filings for S\&P 500 companies (as of December 31, 2024). Rather than clean textbook QA pairs, it resembles terse, jargon-heavy financial search logs paired with multi-paragraph SEC 10-K excerpts.

## Schema & Row Shape (Hugging Face)

| Field | Type | Description |
| :---- | :---- | :---- |
| `_id` | string (8 chars) | Unique record ID (e.g., b33fcee7) |
| `text` | string (\~22–331 chars) | User query (abbreviated financial prompt) |
| `reasoning` | boolean | Multi-step or quantitative reasoning flag |
| `category` | string (8 classes) | Filing topic (e.g., Financials, Risk, Governance) |
| `references` | list\[string\] (1–6 items) | Annotated 10-K passages/tables from HTML |
| `answer` | string (\<= 4.4k chars) | Grounded answer synthesizing evidence |
| `type` | string (7 classes) | Operation tag (e.g., Subtract, Compositional) |

## What Real Examples Feel Like

- **Queries (`text`):** Short, analyst-style prompts rather than self-contained questions (e.g., "Delta in CBOE Data & Access Solutions rev from 2021-23." or "Cboe's earnings impact from market data vs reg fees analysis for ticker."); high acronym and jargon density (most queries carry 3+ domain-specific expressions).  
- **Evidence (`references`):** Unpolished HTML-to-text segments—often ASCII-aligned income statements, balance sheets, employee tables, or footnote blocks with noisy whitespace and dollar/unit headers.  
- **Answers (`answer`):** Concise or multi-paragraph explanations (ranging from very short up to thousands of characters) showing arithmetic or citing specific filing disclosures.

## Task & Reasoning Mix

- **Qualitative vs. quantitative:** Roughly 84.5% qualitative (risks, governance, disclosures, company overview) and 15.5% quantitative (calculations and modeling), with nearly half of quantitative items requiring compositional multi-step math.  
- **Topic spread:** Heavily weighted toward filing sections like company overviews, financial statement analysis, governance, and legal/footnote disclosures.

## Practical Quirks When Evaluating RAG

1. **Ambiguity tests retrieval first:** Queries can omit tickers, periods, or exact metric definitions, making chunking and metadata filtering (company/year/section) as important as embedding similarity.  
2. **Table serialization hurts naive splitters:** Multi-column 10-K tables inside references easily break fixed-size character chunks.  
3. **Variable answer lengths:** Long synthesized answers (up to \~4.4k chars) make lexical overlap metrics (ROUGE/EM) noisy; RAGAS-style faithfulness/correctness and LLM-as-a-judge checks fit better.

## Data Acquisition and Inspection

Download and inspect the benchmark components following strict reproducibility and anti-leakage principles:

- Source the official Hugging Face dataset (Linq-AI-Research/FinDER, pinned revision, train split) and paper (arXiv:2504.15800).  
- Treat text as the query, references as annotated evidence passages, and answer as the Phase 2 generation target.  
- Preserve `_id`, `category`, `reasoning`, and `type` for slice analysis (\~84.5% qualitative vs. \~15.5% quantitative).  
- Parse `10-k.zip` with `zipfile` into searchable text retaining headings, table structure, units, and offsets; record revision and file hashes in a corpus manifest.  
- Enforce anti-leakage: never index QA answers/references as corpus text or use gold company/year labels to filter retrieval.

A minimal inspection script can use `datasets.load_dataset` with `split="train"` and `huggingface_hub.hf_hub_download` for `10-k.zip`. Inspect the ZIP with `zipfile`, record the revision and file hashes in a corpus manifest, and start with a small deterministic slice before scaling to a larger frozen corpus with realistic distractors.

---

# 4\. Data contracts and evidence mapping

Define typed records using dataclasses or Pydantic. Use stable IDs and keep source text separate from QA labels.

- Filing: `filing_id`, `company`, `cik`, `ticker`, `fiscal_year`, `filing_date`, `accession_no`, `source_path`, `text`, `sections`, `tables`, `content_hash`  
- Chunk: `chunk_id`, `filing_id`, `start`, `end`, `text`, `enriched_text`, `section`, `element_type`, `parent_id`, `metadata`  
- Query: `query_id`, `text`, `category`, `reasoning`, `type`, `filter_spec`  
- Gold: `query_id`, `evidence_id`, `reference_text`, `filing_id`, `source_spans`, `mapping_status`  
- Hit: `chunk_id`, `score`, `rank`, `retriever`  
- FilterSpec: `ticker`, `fiscal_years`, `section_hint`, `element_type_hint`, `confidence`, `source`  
- Run: `run_id`, `phase` (distinguishes Phase 1 retrieval runs from Phase 2 generation/judge runs), `config_hash`, `corpus_hash`, `model_revision`, `split_hash`, `hardware`, `timestamp`

Attach deterministic metadata during ingestion:

- `ticker` and `cik` from SEC EDGAR submission metadata / ticker-CIK lookup  
- `filing_year` from `period_of_report` / fiscal year-end date  
- `section` from active heading tracking during parsing  
- `element_type` (`"table"` \| `"narrative"` \| `"footnote"`) from layout parser block classification  
- `metrics_or_topics` (optional list of strings for tie-breaking/auditability)

Map each reference to its filing and one or more spans using exact normalized matching first, then reviewed fuzzy matching. Flag ambiguous/unmapped references explicitly and audit a sample by category. Do not silently treat failed mapping as irrelevant evidence.

---

# 5\. Development and test splits

Use a simple random query split (seed 42, \~70% dev / \~30% test) grouped by exact duplicate questions so duplicates do not cross boundaries. Keep test queries and labels completely out of tuning and index-design decisions.

| Split | Target | Purpose |
| :---- | :---- | :---- |
| Development | \~70% | Run Stage 1 chunking comparison, Stage 2 ladder (E1–E7), Stage 3 metadata filter ablation, Stage 4 embedding models, and tuning. |
| Test | \~30% | Final evaluation of frozen Phase 1 retrieval and Phase 2 generation / judge pipeline. |

# 6\. Metadata Ingestion, Filter Extraction & Indexing

Define and enforce strict contracts for deterministic metadata ingestion, query-time metadata extraction, and dual-index synchronization before running retrieval experiments:

## Deterministic Ingestion Metadata & Contextual Header

- **Field-to-source mapping:**  
  - `ticker` & `cik`: SEC `company_tickers.json` and `submissions/CIK{10-digit}.json` (with cover-page regex fallback).  
  - `filing_year`: `periodOfReport` / fiscal year-end date from EDGAR submission manifest.  
  - `section`: Active heading state tracked during layout parsing (e.g., Item 1A, Item 7).  
  - `element_type`: Layout parser block type (`"table"`, `"narrative"`, or `"footnote"`).  
  - `metrics_or_topics`: Optional list of strings for tie-breaking/auditability; no LLM calls.  
- **Two-pass extraction contract:**  
  - Pass A (file-level): Join EDGAR submission manifest metadata with required SEC `User-Agent` header and verify checksums.  
  - Pass B (block-level): Track `current_section` across parsed blocks and classify `element_type` without LLM calls.  
- **Contextual enrichment header:** Prepend a compact deterministic header to chunk text prior to dense and BM25 indexing as `enriched_text`:

```py
enriched_text = (
    f"[Ticker: {ticker} | CIK: {cik} | FY: {filing_year} "
    f"| Section: {section} | Type: {element_type}]\n{chunk_text}"
)
```

## Query-Time Metadata Filter Extraction (3-Arm Ablation Candidate)

Evaluate three query-time filter modes on the `dev` split (no LLM answer-generation calls):

1. **`text_only` (unfiltered control):** No metadata pre-filter and no contextual header prefix.  
2. **`deterministic`:** S\&P 500 ticker/alias dictionary \+ 4-digit fiscal year regex lookup, with zero-hit fallback to unfiltered hybrid (`BM25 + dense RRF`).  
3. **`llm_primary`:** Structured-output **Gemini 3.1 Flash-Lite** (step-up: **Gemini 3.5 Flash-Lite**) returning `ticker: str | None`, `fiscal_years: list[int]`, `confidence: "high" | "medium" | "low"`.  
- **Enforcement & fallback rules:** Apply hard `WHERE` pre-filters only when `confidence == "high"` (and unambiguous `filing_year`; preserve multi-year ranges rather than over-filtering); treat `section` and `element_type` as soft boosts; always fall back to unfiltered hybrid `BM25 + dense (RRF)` on zero hits.

## Indexing & Control Parity

- **Enriched vs. text-only control:** Maintain strict parity between `enriched_text` (default with deterministic header) and `text_only` via configuration flags so ablation baselines remain directly comparable.  
- **Index alignment:** Ensure lexical (`bm25s`) and dense (`FAISS`) vector indexes share identical chunk IDs, offset manifests, and metadata filters to prevent index desynchronization during hybrid fusion.

# 7\. Retrieval Experiments & Execution Order (Chunking \-\> Ladder \-\> Filter Ablation \-\> Embeddings)

Phase 1 retrieval research executes in a strict, single-pass pipeline: first evaluate and freeze the chunking strategy on dev, then run the retrieval ablation ladder across the frozen corpus, next run the 3-arm metadata filter ablation on the winning Stage 2 retriever, and finally compare embedding models on the exact same chunks before freezing the full retrieval pipeline for Phase 2\. Zero LLM answer-generation calls are made during any of these stages.

## Stage 1 — Chunking Strategy Comparison

Evaluate chunking strategies on a deterministic dev subset using one default embedder before freezing corpus chunk boundaries for indexing and downstream retrieval.

### Layout-Aware Hybrid Chunking Specification

1. **Structural / layout pass:** Parse 10-K HTML/PDF with a layout-aware parser (Docling or Unstructured) preserving table, narrative, and footnote blocks and tracking active headings. Strip running headers/footers from chunk text (retain page numbers in provenance metadata).  
2. **Table handling:** Keep financial tables atomic as Markdown/HTML blocks within token budget (e.g., up to embedding context limits, typically \~1,024–4,096 tokens). If a table exceeds the budget, split by row groups and **repeat the column header row and unit line** on every sub-chunk.  
3. **Narrative & footnote pass:** Target **512–1,024 tokens** with **10–15% overlap**, respecting section and paragraph boundaries.  
4. **Contextual enrichment header:** Prepend deterministic header (`[Ticker: ... | CIK: ... | FY: ... | Section: ... | Type: ...]`) to `enriched_text` for dense and BM25 indexing.

Compare exactly two strategies on dev:

- **Fixed-token baseline:** Fixed-size splitting at 512 tokens with 64 tokens overlap, without layout boundary or table/header preservation.  
- **Layout-aware hybrid:** Prose at 512–1,024 tokens with 10–15% overlap, atomic or header-repeating financial tables, and prepended deterministic contextual enrichment headers.

**Freeze point:** Once evaluated on the dev slice, freeze the winning chunking strategy from Stage 1 before generating the full corpus index used across all subsequent stages. Parent-child table/section hydration is treated as an optional retrieval/reranking context expansion feature for Phase 2 generation.

## Stage 2 — Retrieval Ladder (E1–E7)

Run **E1–E7** on the frozen Stage 1 corpus to isolate each FinDER retrieval mechanism under one consistent default `filter_mode` (keeping `E5` tuning and `E7` reranking comparable across rungs), with zero LLM answer-generation calls.

| Rung | Retriever | Role | Trade-off |
| :---- | :---- | :---- | :---- |
| **E1** | BM25 (bm25s) | Exact match for tickers, IDs, line-item labels, units. | Misses paraphrased narrative disclosures (\~84.5% slice). |
| **E2** | Dense Bi-Encoder (FAISS) | Semantic retrieval for narrative and multi-hop concepts. | Can drop exact numeric constraints, tickers, or table cells. |
| **E3** | Hybrid (BM25 \+ Dense RRF) | Combines lexical precision with dense recall un-tuned. | Ignores score margins; can under-rank exact table matches. |
| **E4** | Learned Sparse (SPLADE) | Neural sparse with financial term/acronym expansion. | Higher compute than BM25; lacks dense semantic framing. |
| **E5** | Tuned BM25 \+ Dense | Dev-tuned k1, b and normalized linear combination. | Risk of dev overfitting; requires strict parity check. |
| **E6** | Multi-Hybrid (SPLADE+Dense) | Fuses learned sparse expansion with dense bi-encoder. | Higher memory/latency; must beat E5 on numeric slice. |
| **E7** | Reranked Hybrid (Cross-Enc) | Two-stage reranking over top-50/100 plus context hydration. | Highest p95 latency; critical for multi-reference queries. |

## Stage 3 — Metadata Filter Ablation

Run the 3-arm `filter_mode` ablation (`text_only`, `deterministic`, `llm_primary`) on the **winning Stage 2 retriever** (e.g., `E7` reranked hybrid, or the highest-performing Stage 2 rung on `dev`) with identical chunk IDs, `top_k`, and zero LLM answer-generation calls:

- **Header vs. filter parity:** Keep the deterministic contextual header (`enriched_text`) consistent across the filtered arms so you do not confound header presence with `WHERE` filtering; preserve `text_only` as the unfiltered, un-prefixed control.  
- **Diagnostics to log:** `Recall@10`, `MRR@10`, `Evidence Coverage`, `All-Evidence Rate`, zero-hit fallback rate, wrong-filter/recall-cliff rate, and `p50`/`p95` latency—stratified across qualitative (\~84.5%) and quantitative (\~15.5%) slices.  
- **Rank-reversal / parity guard:** If the winning `filter_mode` in Stage 3 differs from the filter regime used while tuning `E5` or running `E7`, run a parity spot-check on `E3`/`E5` before freezing Phase 1\.

## Stage 4 — Embedding Model Comparison

Evaluate candidate embedding models across the exact same frozen chunks while holding the Stage 3 header/filter regime constant to determine the optimal embedding backbone before finalizing and freezing the Phase 1 retrieval system for Phase 2 generation:

| Model ID | Context | Role |
| :---- | :---- | :---- |
| `voyage-4-large` | 32k tokens | Primary long-context API embedder (safe for atomic tables) |
| `BAAI/bge-m3` | 8k tokens | Primary open-weight local embedder (dense \+ sparse) |
| `gemini-embedding-2` | 8k tokens | Secondary API / Google ecosystem baseline |

## Execution Flow & Leakage Controls

- **Execution flow:** (1) Execute Stage 1 chunking comparison on the dev set using one default embedder, (2) freeze the winning chunking boundaries from Stage 1, (3) execute Stage 2 retrieval ladder (E1–E7) on the frozen corpus under one consistent default `filter_mode`, (4) execute Stage 3 3-arm metadata filter ablation (`text_only`, `deterministic`, `llm_primary`) on the winning Stage 2 retriever (with a parity spot-check on `E3`/`E5` if a rank reversal occurs), (5) execute Stage 4 embedding comparison evaluating `voyage-4-large`, `BAAI/bge-m3`, and `gemini-embedding-2` on the same frozen chunks under the selected filter regime, and (6) confirm and freeze the winning retrieval system for Phase 2 (keeping non-default filter modes available via config flags). Zero LLM answer-generation calls occur in Stages 1–4.  
- **Leakage & slice controls:** Fit all k1, b, fusion weights, and filter-confidence thresholds strictly on the dev split; run paired significance tests against E3; report qualitative (\~84.5%) and quantitative (\~15.5%) slices separately.

---

# 8\. Metrics and reporting

**Phase 1 Retrieval Metrics:** Report `Recall@k`, `Precision@k`, `nDCG@k`, `MRR@k`, `Hit@k`, `MAP@k`, Evidence Coverage (`Cov@k`), All-Evidence Rate (`AllEv@k`) at every configured cutoff (`k` = 5/10/20/50; headline tables use @10), and `p50`/`p95` latency (computed over span-mapped `qrels` with unmapped references explicitly excluded/reported from denominators). Stratify all metrics across **qualitative (\~84.5%) vs. quantitative (\~15.5%)** slices and run paired statistical significance tests anchored to `E3`.

> **Implementation note (metric schema v2):** `Cov@k`, `AllEv@k` and the added `PartialCov@k` are span-based in `finder-lab`: a reference counts as covered only when the union of the top-k chunks' source spans covers 100% of its canonical span. For these three reference-level metrics, references whose mapping failed stay **in** the denominator with zero coverage and are reported separately (mapping-failure counts and rate in `summary.json`). The exclusion above still applies to the chunk-level metrics (Recall/Precision/nDCG/MRR/Hit/MAP). See `docs/Retrieval Metrics.md`.

**Stage 3 & 4 Filter / Failure Diagnostics:** Log zero-hit fallback rate, wrong-filter / recall-cliff rate (queries where a hard `WHERE` filter dropped the gold filing), filter-extraction `p50`/`p95` overhead, and index/reranker memory footprint.

**Phase 2 Generation & Judge Metrics:** Pair RAGAS (`Context Recall`, `Faithfulness`, `Answer Correctness`) with deterministic numeric tolerance checks (exact/relative error pass rate, e.g., ±1% or exact dollar/unit match), citation precision/recall against mapped gold spans, mis-citation and ungrounded-extrapolation rates, abstention accuracy / false-abstention rate, and `POST /query` `p50`/`p95` latency plus timeout/fallback counts.

> **Implementation note (generation eval schema v2):** The implemented Phase 2 evaluation replaces the metrics above. One shared LLM judge call per generated answer scores **Answer Correctness** (numeric checks are part of the rubric) and **Faithfulness** (claim-level support computed against the exact generator context). Citation Alignment, Abstention Rate (with reasons), Context PartialCov/Cov/AllEv, p50/p95 latency, token cost and Error Rate are computed locally. RAGAS is not used. See [Generation_Evaluation.md](Generation_Evaluation.md).

## Table 1: Stage 2 Retrieval Ladder (E1–E7)

| Experiment | R@10 | P@10 | nDCG@10 | MRR@10 | Hit@10 | Cov@10 | AllEv@10 | Fallback % | p95 ms |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| E1 BM25 | — | — | — | — | — | — | — | — | — |
| E2 Dense | — | — | — | — | — | — | — | — | — |
| E3 BM25 \+ dense, RRF | — | — | — | — | — | — | — | — | — |
| E4 SPLADE | — | — | — | — | — | — | — | — | — |
| E5 Tuned BM25 \+ dense | — | — | — | — | — | — | — | — | — |
| E6 SPLADE \+ dense | — | — | — | — | — | — | — | — | — |
| E7 Best \+ reranker | — | — | — | — | — | — | — | — | — |

## Table 2: Stage 3 Metadata Filtering Ablation

| Filter Arm | R@10 | P@10 | nDCG@10 | MRR@10 | Hit@10 | Cov@10 | AllEv@10 | Fallback % | Recall-Cliff % | p95 ms |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| `text_only` | — | — | — | — | — | — | — | — | — | — |
| `deterministic` | — | — | — | — | — | — | — | — | — | — |
| `llm_primary` | — | — | — | — | — | — | — | — | — | — |

## Table 3: Stage 4 Embedding Model Comparison

| Embedding Model / Mode | R@10 | P@10 | nDCG@10 | MRR@10 | Hit@10 | Cov@10 | AllEv@10 | Truncation % | p95 ms |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| `voyage-4-large` (dense) | — | — | — | — | — | — | — | — | — |
| `BAAI/bge-m3` (dense-only) | — | — | — | — | — | — | — | — | — |
| `BAAI/bge-m3` (dense \+ native sparse) | — | — | — | — | — | — | — | — | — |
| `gemini-embedding-2` (dense) | — | — | — | — | — | — | — | — | — |

---

# 9\. Phase 2 Grounded Generation Specification

Phase 2 builds directly on top of the frozen Phase 1 retrieval system. It consumes the top retrieved and hydrated chunks to generate strictly grounded, cited financial answers via FastAPI and an optional bounded LangGraph workflow, evaluating end-to-end performance using RAGAS and deterministic numeric checks.

## CLI & Configuration Contract

All pipeline runs and evaluations are controlled via deterministic, versioned YAML configuration files stored under `configs/` (e.g., `configs/generation/rag_baseline.yaml`). The unified CLI interface provides consistent commands across both development and automated testing:

- `inspect-data`: Validates integrity of raw FinDER splits, 10-k.zip archives, and manifest checksums.  
- `prepare`: Parses filings, executes evidence span mapping, and normalizes tabular and narrative blocks.  
- `split`: Generates reproducible dev (\~70%) and test (\~30%) query partitions grouped by question deduplication.  
- `index`: Builds or updates lexical (`bm25s`) and dense (`FAISS`) vector stores for frozen chunk manifests.  
- `evaluate`: Executes evaluation suites on designated splits (Phase 1 retrieval IR metrics or Phase 2 generation judges).  
- `compare`: Runs paired significance tests and slice-level diff analysis across logged artifact runs.

## Grounded Generation Pipeline & Prompting

The generation component enforces zero ungrounded hallucination and strict citation provenance:

- **Context assembly:** Ingests the top-k candidates from the frozen Phase 1 retriever with parent table/section hydration, prepending standardized provenance headers: `[Ref ID: <id> | Ticker: <ticker> | FY: <year> | Section: <section>]`.  
- **Strict source-only synthesis:** Models are instructed to rely exclusively on the provided context. Every factual statement and quantitative claim must include inline citation tags (e.g., `[Ref 1]` or `[Ref 2, 3]`) directly mapping back to chunk IDs.  
- **Abstention and refusal policy:** When retrieved evidence is insufficient, contradictory, or lacks decisive metric data, the generator must explicitly abstain using a standardized refusal formula rather than guessing or interpolating.

## Optional Bounded LangGraph Workflow

For advanced queries requiring iterative retrieval, an optional stateful LangGraph workflow can be orchestrated:

- **State transition graph:** `query -> retrieve -> rerank -> assess_evidence -> [generate | reformulate -> retrieve | abstain]`.  
- **Bounded iteration caps:** Enforce a hard ceiling of at most 2 query reformulations or retrieval retries. If the evidence sufficiency threshold is not met after the maximum iterations, the workflow routes deterministically to abstention to guarantee low latency and prevent infinite cycles.

## FastAPI POST /query Endpoint Design

The production serving endpoint wraps the generation pipeline with structured request and response contracts:

- **Request schema:** Accepts `query: str`, optional `ticker_hint: str | None`, optional `fiscal_year_hint: int | None`, and `top_k: int = 5`.  
- **Response schema:** Returns `answer: str`, `citations: list[CitationRecord]` (with chunk IDs, filing metadata, and text spans), `abstained: bool`, `confidence: float`, and `latency_ms: dict breakdown`.  
- **Resilience & latency guards:** Strict timeouts on LLM calls, graceful degradation on upstream rate limits, and structured JSON logging for all exceptions and fallbacks.

## Phase 2 Evaluation & Verification

Answer generation is validated against ground-truth pairs on the test split using complementary automated evaluators:

- **RAGAS framework:** Measure Context Recall, Faithfulness, and Answer Correctness across qualitative and quantitative queries.  
- **Deterministic numeric tolerance checks:** On quantitative questions, extract numerical outputs and compare against gold values within configurable relative/absolute tolerance thresholds (e.g., ±1% margin or exact dollar match).  
- **Citation audit & error analysis:** Evaluate citation precision and recall against mapped gold spans; systematically log hallucination, ungrounded extrapolation, and mis-citation failures for continuous diagnostics.

> **Implementation note:** Superseded by the shared-judge design in [Generation_Evaluation.md](Generation_Evaluation.md). Tuning and debugging use `dev`. `test` runs require a frozen config.

---

# 10\. Testing, delivery, and Copilot instructions

Keep CI offline by default with unit tests for tokenization, ID stability, source offsets, metric formulas, RRF, score normalization, reranker ordering, and failure classification. Implement one milestone at a time, record actual results, and never fabricate metrics.

## Systematic Retrieval Failure Analysis (`src/finder_lab/evaluation/failure_analysis.py`)

Implement a shared, automated failure-analysis module inside `evaluation/` that grows across `E1–E7`, Stage 3, Stage 4, and Phase 2 without turning manual review into a blocking step:

- **Per-query diagnostic logging:** Emit `per_query.jsonl` and `failures.jsonl` under ignored run artifacts (e.g., `artifacts/runs/<run_id>/`, keeping only compact summary diffs in `results/` for Git hygiene) recording `query_id`, gold `evidence_id`s / mapped `chunk_id`s, retrieved `chunk_id`s and ranks, missing evidence at `K`, `Recall@K`, `Cov@K`, `AllEv@K`, `filter_spec`, and `fallback_triggered`.  
- **Deterministic root-cause tagging (precedence order):** Assign one primary candidate label per failed query—`MAPPING_ERROR` → `FILTER_CLIFF` → `CHUNKING_MISS` → `RETRIEVAL_MISS` → `RERANKER_DROP` → `CONTEXT_TRUNCATION` → `GENERATION_FAITHFULNESS` / `NUMERIC_REASONING_FAIL` / `ABSTENTION_ERROR`—then audit a small stratified sample (\~25–50 queries across qualitative/quantitative and table/narrative slices) to verify root causes against source filings.  
- **Stage-by-stage evolution:** Start in `E1` (missing/low-ranked lexical evidence), add fusion/weight-tuning losses in `E3–E6`, add reranker promotion/demotion diffs in `E7`, tag zero-hit fallbacks and wrong-filter recall cliffs in Stage 3, track table-truncation/embedding regressions in Stage 4, and join retrieval misses with RAGAS `Context Recall` and numeric checks in Phase 2\.  
- **Pairwise experiment diffs:** Generate compact comparison reports (`fixed`, `regressed`, and `persistent_misses` query sets) across rungs, filter arms, and embedding backbones.

---

# References

- FinDER release: [https\://huggingface.co/datasets/Linq-AI-Research/FinDER](https://huggingface.co/datasets/Linq-AI-Research/FinDER)  
- FinDER paper: [https\://arxiv.org/abs/2504.15800](https://arxiv.org/abs/2504.15800)  
- SPLADE paper: [https\://arxiv.org/abs/2107.05720](https://arxiv.org/abs/2107.05720)  
- BEIR evaluation conventions: [https\://github.com/beir-cellar/beir](https://github.com/beir-cellar/beir)  
- LangGraph overview: [https\://docs.langchain.com/oss/python/langgraph/overview](https://docs.langchain.com/oss/python/langgraph/overview)  
- Copilot repository instructions: [https\://docs.github.com/en/copilot/how-tos/copilot-in-your-ide/customize-copilot/configure-custom-instructions/add-repository-instructions-in-your-ide](https://docs.github.com/en/copilot/how-tos/copilot-in-your-ide/customize-copilot/configure-custom-instructions/add-repository-instructions-in-your-ide)