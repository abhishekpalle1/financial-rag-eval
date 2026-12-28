# data/ (local only, excluded from Git)

Expected layout after the deferred, network-enabled download step (see the top-level README):

```
data/
  raw/
    finder_qa.jsonl        # FinDER train split exported to JSONL (pinned HF revision)
    10-k.zip               # FinDER filing archive
    company_tickers.json   # SEC ticker -> CIK lookup (optional)
    submissions/           # SEC submissions/CIK##########.json (optional)
  processed/               # outputs of `finder-lab prepare` and `finder-lab split`
```

FinDER is released under CC BY-NC 4.0. Review the terms before commercial use or redistribution.