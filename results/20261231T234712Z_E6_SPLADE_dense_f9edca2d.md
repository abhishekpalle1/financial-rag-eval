# Run 20261231T234712Z_E6_SPLADE_dense_f9edca2d

- label: `E6 SPLADE + dense`  split: `dev`  rung: `E6`
- filter_mode: `deterministic`  text_field: `enriched_text`  chunking: `fixed`
- reportable: **True**
- metric schema: v2 (span_union)
- qrels: 3993 queries with references (3246 with chunk relevance labels); 820/4278 references failed mapping (zero coverage)

| slice | n | recall@10 | precision@10 | ndcg@10 | mrr@10 | hit@10 | partialcov@10 | cov@10 | allev@10 | fallback % | cliff % | p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 3993 | 0.3468 | 0.0801 | 0.2619 | 0.3019 | 0.5360 | 0.3293 | 0.2019 | 0.1951 | 2.6 | 1.5 | 67.1 |
| qualitative | 3215 | 0.3499 | 0.0843 | 0.2691 | 0.3152 | 0.5442 | 0.3271 | 0.2007 | 0.1922 | 2.3 | 1.5 | 67.4 |
| quantitative | 778 | 0.3350 | 0.0641 | 0.2344 | 0.2517 | 0.5052 | 0.3384 | 0.2069 | 0.2069 | 3.9 | 1.3 | 66.0 |

## Metrics by k

| slice | k | recall | precision | ndcg | mrr | map | hit | partialcov | cov | allev |
|---|---|---|---|---|---|---|---|---|---|---|
| all | @5 | 0.2600 | 0.1175 | 0.2265 | 0.2880 | 0.1756 | 0.4335 | 0.2541 | 0.1367 | 0.1325 |
| all | @10 | 0.3468 | 0.0801 | 0.2619 | 0.3019 | 0.1926 | 0.5360 | 0.3293 | 0.2019 | 0.1951 |
| all | @20 | 0.4574 | 0.0537 | 0.2980 | 0.3099 | 0.2051 | 0.6494 | 0.4208 | 0.2845 | 0.2750 |
| all | @50 | 0.6135 | 0.0293 | 0.3387 | 0.3143 | 0.2143 | 0.7770 | 0.5373 | 0.4131 | 0.4030 |
| qualitative | @5 | 0.2636 | 0.1244 | 0.2338 | 0.3018 | 0.1812 | 0.4457 | 0.2536 | 0.1352 | 0.1300 |
| qualitative | @10 | 0.3499 | 0.0843 | 0.2691 | 0.3152 | 0.1986 | 0.5442 | 0.3271 | 0.2007 | 0.1922 |
| qualitative | @20 | 0.4564 | 0.0558 | 0.3042 | 0.3228 | 0.2109 | 0.6525 | 0.4125 | 0.2799 | 0.2681 |
| qualitative | @50 | 0.6116 | 0.0303 | 0.3449 | 0.3270 | 0.2202 | 0.7760 | 0.5270 | 0.4061 | 0.3935 |
| quantitative | @5 | 0.2462 | 0.0913 | 0.1991 | 0.2355 | 0.1543 | 0.3873 | 0.2559 | 0.1427 | 0.1427 |
| quantitative | @10 | 0.3350 | 0.0641 | 0.2344 | 0.2517 | 0.1700 | 0.5052 | 0.3384 | 0.2069 | 0.2069 |
| quantitative | @20 | 0.4612 | 0.0457 | 0.2745 | 0.2614 | 0.1834 | 0.6377 | 0.4551 | 0.3033 | 0.3033 |
| quantitative | @50 | 0.6206 | 0.0257 | 0.3155 | 0.2662 | 0.1922 | 0.7806 | 0.5801 | 0.4422 | 0.4422 |

— = not in this run's summary (e.g. a run saved before every metric was computed at every k) or no query in the slice defines it.

Failure tags: MAPPING_ERROR=785, FILTER_CLIFF=57, CHUNKING_MISS=369, RETRIEVAL_MISS=2003
