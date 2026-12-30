# results/

Compact, Git-tracked summaries only (Markdown tables and small JSON files).
Raw per-query outputs live under `artifacts/runs/<run_id>/`.

Every `finder-lab evaluate` run writes `<run_id>.json` (the same JSON it prints) and
`<run_id>.md` (run bullets, slice table, metrics at @5/@10/@20/@50, failure tags).
Rebuild them from `artifacts/runs/` with `uv run finder-lab report --backfill`
(add `--dry-run` to preview). Backfill writes missing JSON, keeps existing JSON and
rewrites every Markdown file.

No experiment has been run yet. Never add numbers here that were not produced by a logged run.
Cite only runs whose JSON has `"reportable": true`.