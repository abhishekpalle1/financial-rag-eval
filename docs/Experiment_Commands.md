# Experiment Commands & Provenance

Full reproducible CLI commands, config-edit notes, and dataset-provenance verification steps for running Stages 0–6 of `finder-rag`.

## Stage 0–6 Commands

Stages 0–4 use `dev` only; `test` is used only after `frozen: true`. `<E3>` and similar placeholders stand for a `run_id`.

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

## Report Table Commands

Add `--slice qualitative|quantitative` for per-slice versions.

```bash
uv run finder-lab report --table ladder     --runs artifacts/runs/<E1> artifacts/runs/<E2> artifacts/runs/<E3> artifacts/runs/<E4> artifacts/runs/<E5> artifacts/runs/<E6> artifacts/runs/<E7> --out results/table1_ladder.md
uv run finder-lab report --table filters    --runs artifacts/runs/<text_only> artifacts/runs/<deterministic> artifacts/runs/<llm_primary> --out results/table2_filters.md
uv run finder-lab report --table embeddings --runs artifacts/runs/<voyage_4_large> artifacts/runs/<bge_m3_dense> artifacts/runs/<bge_m3_dense_sparse> artifacts/runs/<gemini_embedding_2> --out results/table3_embeddings.md
uv run finder-lab report --table generation --runs artifacts/runs/<gen_dev> artifacts/runs/<gen_test> --out results/stage6_generation.md
```

## Stage 0 Data Files (`data/processed/`)

| File | Role | Used by |
|---|---|---|
| `filings.jsonl` | Corpus: parsed 10-K filings extracted from `10-k.zip` | `chunk`, `index`, and linking `gold.jsonl` references to filing spans |
| `queries.jsonl` | The questions being evaluated | Retrieval and generation |
| `gold.jsonl` | Retrieval ground truth: the filing and source spans each reference maps to | Chunk-level qrels; span-based reference coverage; Phase 2 citation alignment and context coverage |
| `answers.jsonl` | Generation ground truth: the expected final answer, kept apart from queries | Phase 2 judge only (Answer Correctness); never sent to the generator |

Unmapped `gold.jsonl` references have no span in `filings.jsonl`, so no local retriever can find them:
- **Chunk-level metrics** (Recall, Precision, nDCG, MRR, Hit, MAP) leave them out of the denominators and report them in `excluded_by_reason`.
- **Reference coverage** (PartialCov, Cov, AllEv) keeps them in the denominator with zero coverage, and reports them in `qrels.references` (`n_unmapped`, `mapping_failure_rate`).

## Config Edits Between Stages

- **Stage 2:** Copy `tuning.json` `overrides` (`index.bm25.k1`, `index.bm25.b`, fusion weights) into `e5_tuned.yaml`, and point `e7_reranked.yaml` at the best of E1–E6.
- **Unexpected winners:** propagate them through `base.yaml` (`chunking`, `index.text_field`), the `extends:` of `configs/filters/*`, or `-o filter.mode=<mode>` on `configs/embeddings/*`.
- **Freeze:** set the winners and `frozen: true` in [configs/phase1_frozen.yaml](../configs/phase1_frozen.yaml).
- **Phase 2:** [rag_baseline.yaml](../configs/generation/rag_baseline.yaml) sets `workflow: single_pass` (`bounded` is an optional experiment), the generator `generation.llm.model: gemini-3.5-flash-lite`, `generation.judge` (independent model `gemini-3.1-flash-lite`, timeout, token limit, `prompt_version: judge-v2`, cache) and `generation.pricing` (per-model rates with a `source` and check date).

## Dataset Provenance

A run is reportable only if its corpus is tied, by hash, to one commit of `Linq-AI-Research/FinDER`:
1. `dataset.revision` in [configs/base.yaml](../configs/base.yaml) holds a full 40-character commit SHA. A branch (`main`), tag or short SHA is rejected.
2. `download` or `verify-data` writes `data/raw/download_manifest.json` only if, at that commit, the local `10-k.zip` SHA-256 equals upstream LFS metadata and the local QA records hash equals the upstream `train` split's canonical per-record hash.
3. `prepare` copies that record into `corpus_manifest.json` (`dataset_revision`, `provenance`) only if the files it parses are byte-identical to the verified ones.
4. `evaluate` requires `dataset.revision` == `dataset_revision` == `provenance.revision`, with matching repo, split and hashes.

**Get the SHA via CLI** (with `HF_TOKEN` set):

```bash
uv run python -c "from huggingface_hub import HfApi; print(HfApi().dataset_info('Linq-AI-Research/FinDER').sha)"
```

**Verify or re-download:**

```bash
uv sync --extra dev --extra api --extra data
export HF_TOKEN=hf_...; export FINDER_ALLOW_NETWORK=1
uv run finder-lab verify-data --config configs/base.yaml   # existing data/raw files; stamps corpus_manifest.json if hashes match
uv run finder-lab download    --config configs/base.yaml   # or fresh download at the pinned commit
uv run finder-lab inspect-data --config configs/base.yaml  # download_checks.verified_revision == <sha>; dataset_reportability.reasons == []
```

**What to rebuild:**

| Outcome | Rebuild |
|---|---|
| `verify-data` stamps the existing corpus (`corpus_manifest.stamped: true`) | Nothing. `filings.jsonl`, `gold.jsonl`, `splits.json`, chunks and indexes are reused. Re-run `tune`/`evaluate` for reportable runs. |
| Raw files verified, but the corpus was prepared from other bytes | `prepare` → `chunk` → `index` → `tune`/`evaluate`. |
| Fresh `download` | `prepare` → `chunk` → `index` → `tune`/`evaluate`. |

Notes:
- Don't `split --force` unless the query IDs changed. `splits.json` is immutable, and `prepare` never touches it.
- Replaced manifests are kept once as `*.pre-verify.json`.
- Confirm `"reportable": true` and `"non_reportable_reasons": []` in `artifacts/runs/<run_id>/summary.json` (and `results/<run_id>.json`).
