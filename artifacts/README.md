# artifacts/ (local only, excluded from Git)

- `chunks/<strategy>/` - chunk manifests (`chunks.jsonl`, `manifest.json`)
- `indexes/<index_name>/` - aligned BM25 / dense / sparse indexes sharing one chunk-ID list
- `runs/<run_id>/` - `run.json`, `summary.json`, `per_query.jsonl`, `failures.jsonl`