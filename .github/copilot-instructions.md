# Copilot instructions: finder-rag

The source of truth is `docs/FinDER_Retrieval_Spec.md`. Code lives in `src/finder_lab/`. The CLI entry point is `finder_lab.cli:main` (`finder-lab`).

## Non-negotiables
- **Never fabricate metrics.**
  - Only numbers produced by a logged run under `artifacts/runs/<run_id>/` may appear in `results/` or docs.
  - Only runs with `"reportable": true` may be cited.
  - `evaluation/runner.py::non_reportable_reasons` decides reportability.
- **No test-split leakage.**
  - Tuning, selection and debugging use `dev` only.
  - `guard_split` refuses `test` unless the config has `frozen: true`.
- **Offline by default.**
  - Remote calls go through the `utils/env.py` gates (`FINDER_ALLOW_NETWORK=1` plus the provider credential).
  - Heavy libraries (torch, sentence-transformers, faiss, bm25s, google-genai, voyageai, ragas, langgraph) must be lazy-imported inside the backend that needs them.
- **Data stays out of Git.** FinDER is CC BY-NC 4.0; `data/` and `artifacts/` are ignored.

## Conventions
- **Config-driven experiments.**
  - Add a YAML under `configs/` (use `extends:`) rather than code flags.
  - Config models in `config.py` are strict pydantic models.
  - Configs that change only one variable must keep every other setting identical to their baseline.
- **Aligned indexes.** All index components share one chunk-ID list. `IndexBundle.load` raises `IndexAlignmentError` on mismatch.
- **Injectable backends.**
  - Retrievers, encoders, rerankers, filter extractors and LLM clients are built via factories and can be replaced by the offline stand-ins: `hashing`, `lexical_tf`, `token_overlap`, `offline_rules`, `offline_extractive`, `ScriptedLLMClient`.
  - Stand-ins exist for tests and smoke runs only.
- **Evidence mapping.** Unmapped and ambiguous gold is reported, never silently counted as irrelevant.
- **Grounded generation.**
  - Every factual or numeric sentence needs `[Ref n]` citations.
  - Unsupported numbers lower confidence.
  - Insufficient evidence or an LLM timeout leads to abstention or degradation, never a 500.
  - The bounded workflow allows at most 2 reformulations.

## Testing
- Run `python -m pytest`. Tests are offline and use `tests/fixtures/` through the fixtures in `tests/conftest.py`.
- Add focused tests next to the existing module tests.
- Cover new CLI paths in `tests/test_cli_e2e.py`.
- Lint with `ruff check src tests` (line length 100) when ruff is installed.
