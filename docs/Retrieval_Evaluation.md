# Retrieval Metrics: A Worked Example

This walkthrough uses one FinDER-style query to calculate all nine Phase 1 retrieval metrics at **k = 10**, step by step. It compares fixed 512-token chunking with layout-aware chunking.

> The numbers are illustrative, not results from a run. They match what `finder-lab` computes (the example is a unit test in [tests/test_metrics.py](../tests/test_metrics.py)); [Section 7](#7-how-finder-lab-computes-span-coverage) covers the implementation details.

## 1. Ground truth

A FinDER query requires three references.

| Reference | Information needed |
|---|---|
| R1 | Revenue in 2021 |
| R2 | Revenue in 2023 |
| R3 | Explanation of revenue growth |

Each reference is split into multiple chunks. Assume equal-sized, non-overlapping portions, all of which are needed to cover the reference completely.

## 2. Chunking results

| Reference | Fixed 512 chunks | Layout-aware chunks |
|---|---|---|
| R1 | F1, F2, F3 | L1, L2 |
| R2 | F4, F5 | L3, L4 |
| R3 | F6, F7 | L5, L6 |
| **Total relevant chunks** | **7** | **6** |

Both methods have the same three ground-truth references. Their chunk counts differ.

## 3. Top 10 retrieval results

| Rank | Fixed 512 | Layout-aware |
|---|---|---|
| 1 | F1 (R1) ✅ | L1 (R1) ✅ |
| 2 | F4 (R2) ✅ | L3 (R2) ✅ |
| 3 | F6 (R3) ✅ | L5 (R3) ✅ |
| 4 | Irrelevant | L2 (R1) ✅ |
| 5 | F2 (R1) ✅ | Irrelevant |
| 6 | F5 (R2) ✅ | L4 (R2) ✅ |
| 7 | Irrelevant | L6 (R3) ✅ |
| 8 | Irrelevant | Irrelevant |
| 9 | Irrelevant | Irrelevant |
| 10 | Irrelevant | Irrelevant |

**Fixed 512**
- Retrieved 5 of 7 relevant chunks.
- Missed F3 and F7.

**Layout-aware**
- Retrieved 6 of 6 relevant chunks.
- Missed no relevant chunks.

The corresponding binary relevance vectors are:

```
Fixed 512     [1, 1, 1, 0, 1, 1, 0, 0, 0, 0]
Layout-aware  [1, 1, 1, 1, 0, 1, 1, 0, 0, 0]
```

---

## 4. Calculate each metric

### Metric 1 — Recall@10

**Question:** How many of all relevant chunks did we retrieve?

$$
Recall@10=\frac{\text{Relevant chunks retrieved}}{\text{Total relevant chunks}}
$$

**Fixed 512.** Retrieved F1, F2, F4, F5, F6.

$$
Recall@10=\frac{5}{7}=\boxed{0.714}
$$

**Layout-aware.** Retrieved L1, L2, L3, L4, L5, L6.

$$
Recall@10=\frac{6}{6}=\boxed{1.000}
$$

| Fixed 512 | Layout-aware |
|---|---|
| 71.4% | 100% |

**Interpretation:** Layout-aware retrieved every relevant chunk. The denominator depends on how the documents were chunked.

---

### Metric 2 — Precision@10

**Question:** How many of the 10 retrieved chunks are relevant?

$$
Precision@10=\frac{\text{Relevant chunks retrieved}}{10}
$$

**Fixed 512**

$$
Precision@10=\frac{5}{10}=\boxed{0.500}
$$

**Layout-aware**

$$
Precision@10=\frac{6}{10}=\boxed{0.600}
$$

| Fixed 512 | Layout-aware |
|---|---|
| 50% | 60% |

**Interpretation:** Layout-aware has fewer irrelevant chunks in its top 10.

---

### Metric 3 — nDCG@10

**Question:** Are relevant chunks ranked near the top?

This example uses binary relevance, where relevant chunks receive 1 and irrelevant chunks receive 0.

**Step 1 — Calculate DCG**

$$
DCG@10=\sum_{i=1}^{10}\frac{rel(i)}{\log_2(i+1)}
$$

| Rank | Rank weight | Fixed relevance | Layout relevance |
|---|---|---|---|
| 1 | 1.000 | 1 | 1 |
| 2 | 0.631 | 1 | 1 |
| 3 | 0.500 | 1 | 1 |
| 4 | 0.431 | 0 | 1 |
| 5 | 0.387 | 1 | 0 |
| 6 | 0.356 | 1 | 1 |
| 7 | 0.333 | 0 | 1 |
| 8 | 0.315 | 0 | 0 |
| 9 | 0.301 | 0 | 0 |
| 10 | 0.289 | 0 | 0 |

Fixed 512:

$$
DCG=1+0.631+0.500+0.387+0.356=\boxed{2.874}
$$

Layout-aware:

$$
DCG=1+0.631+0.500+0.431+0.356+0.333=\boxed{3.251}
$$

**Step 2 — Calculate ideal DCG**

The ideal ranking places all relevant chunks first, up to k of them.

Fixed 512 has 7 relevant chunks.

```
Ideal [1, 1, 1, 1, 1, 1, 1, 0, 0, 0]
```

$$
IDCG=1+0.631+0.500+0.431+0.387+0.356+0.333=\boxed{3.638}
$$

Layout-aware has 6 relevant chunks.

```
Ideal [1, 1, 1, 1, 1, 1, 0, 0, 0, 0]
```

$$
IDCG=1+0.631+0.500+0.431+0.387+0.356=\boxed{3.305}
$$

**Step 3 — Normalize**

$$
nDCG@10=\frac{DCG@10}{IDCG@10}
$$

| Method | Calculation | nDCG@10 |
|---|---|---|
| Fixed 512 | 2.874 / 3.638 | **0.790** |
| Layout-aware | 3.251 / 3.305 | **0.984** |

**Interpretation:** Layout-aware has a nearly ideal ranking under these chunk-level relevance labels.

---

### Metric 4 — MRR@10

**Question:** At what rank does the first relevant chunk appear?

For one query, calculate the reciprocal rank:

$$
RR@10=\frac{1}{\text{Rank of first relevant chunk}}
$$

If no relevant chunk appears in the top 10, RR@10 is 0. The same formula gives MRR@k at every configured cutoff (MRR@5, MRR@20, MRR@50): RR@k is 0 unless the first relevant chunk is within the top k, so MRR@k never decreases as k grows.

**Fixed 512.** F1 is relevant and appears at rank 1.

$$
RR@10=\frac{1}{1}=\boxed{1.000}
$$

**Layout-aware.** L1 is relevant and appears at rank 1.

$$
RR@10=\frac{1}{1}=\boxed{1.000}
$$

| Fixed 512 | Layout-aware |
|---|---|
| 1.000 | 1.000 |

**Interpretation:** Both methods find a relevant chunk immediately. MRR cannot distinguish their remaining retrieval quality here.

Strictly, MRR is the average reciprocal rank across queries.

---

### Metric 5 — Hit@10

**Question:** Did we retrieve at least one relevant chunk?

$$
Hit@10=
\begin{cases}
1 & \text{if at least one relevant chunk is retrieved}\\
0 & \text{otherwise}
\end{cases}
$$

| Method | Result |
|---|---|
| Fixed 512 | **1** |
| Layout-aware | **1** |

**Interpretation:** Both methods succeed at finding something relevant. This metric does not measure completeness.

---

### Metric 6 — MAP@10

**Question:** How well are the relevant chunks distributed through the ranking?

For one query, first calculate **Average Precision (AP@10)**. MAP@10 is the average AP@10 across queries. `finder-lab` uses this convention:

$$
AP@10=\frac{\sum_{i=1}^{10}Precision@i \cdot rel(i)}{\min(R,10)}
$$

Here, $R$ is the total number of relevant chunks. Precision is only counted at ranks where a relevant chunk appears.

**Fixed 512**

| Rank | Relevant? | Relevant so far | Precision at rank |
|---|---|---|---|
| 1 | ✅ | 1 | 1/1 = 1.000 |
| 2 | ✅ | 2 | 2/2 = 1.000 |
| 3 | ✅ | 3 | 3/3 = 1.000 |
| 4 | ❌ | 3 | Ignored |
| 5 | ✅ | 4 | 4/5 = 0.800 |
| 6 | ✅ | 5 | 5/6 = 0.833 |
| 7–10 | ❌ | 5 | Ignored |

Total relevant chunks = 7.

$$
AP@10=\frac{1+1+1+0.800+0.833}{7}=\frac{4.633}{7}=\boxed{0.662}
$$

**Layout-aware**

| Rank | Relevant? | Relevant so far | Precision at rank |
|---|---|---|---|
| 1 | ✅ | 1 | 1/1 = 1.000 |
| 2 | ✅ | 2 | 2/2 = 1.000 |
| 3 | ✅ | 3 | 3/3 = 1.000 |
| 4 | ✅ | 4 | 4/4 = 1.000 |
| 5 | ❌ | 4 | Ignored |
| 6 | ✅ | 5 | 5/6 = 0.833 |
| 7 | ✅ | 6 | 6/7 = 0.857 |
| 8–10 | ❌ | 6 | Ignored |

Total relevant chunks = 6.

$$
AP@10=\frac{1+1+1+1+0.833+0.857}{6}=\frac{5.690}{6}=\boxed{0.948}
$$

| Fixed 512 | Layout-aware |
|---|---|
| 0.662 | 0.948 |

**Interpretation:** Layout-aware retrieves more relevant chunks and places them earlier.

For a dataset of $N$ queries:

$$
MAP@10=\frac{1}{N}\sum_{q=1}^{N}AP_q@10
$$

---

### Metric 7 — Cov@10

**Question:** How many of the three original references are fully covered?

This is where the distinction between chunks and references becomes important. A reference is covered when the union of the retrieved chunks' source spans covers 100% of it. Several chunks can cover it jointly; one chunk that covers only part of it is not enough.

$$
Cov@10=\frac{\text{Fully covered references}}{\text{Total references}}
$$

**Step 1 — Evaluate each reference**

| Reference | Fixed 512 | Layout-aware |
|---|---|---|
| R1 | F1, F2 retrieved. F3 missing. ❌ | L1, L2 retrieved. ✅ |
| R2 | F4, F5 retrieved. ✅ | L3, L4 retrieved. ✅ |
| R3 | F6 retrieved. F7 missing. ❌ | L5, L6 retrieved. ✅ |

**Step 2 — Assign binary coverage**

| Reference | Fixed 512 | Layout-aware |
|---|---|---|
| R1 | 0 | 1 |
| R2 | 1 | 1 |
| R3 | 0 | 1 |
| **Total covered** | **1** | **3** |

**Step 3 — Calculate coverage**

Fixed 512:

$$
Cov@10=\frac{0+1+0}{3}=\boxed{0.333}
$$

Layout-aware:

$$
Cov@10=\frac{1+1+1}{3}=\boxed{1.000}
$$

| Fixed 512 | Layout-aware |
|---|---|
| 33.3% | 100% |

**Interpretation:** Fixed 512 retrieved some content from all three references, but fully covered only R2. This is why its chunk recall is **71.4%**, while its full reference coverage is **33.3%**.

---

### Metric 8 — PartialCov@10

**Question:** On average, what fraction of each reference's text did we retrieve?

Cov@10 gives no credit for partly retrieved references. PartialCov@10 does. For each reference:

$$
coverage(R)=\frac{\text{Unique reference characters covered by retrieved chunks}}{\text{Total reference characters}}
$$

$$
PartialCov@10=\frac{\sum_{R} coverage(R)}{\text{Total references}}
$$

"Unique" means the union of the covered characters: overlapping or redundant chunks never count the same text twice. Each reference has equal weight within the query.

| Reference | Fixed 512 | Layout-aware |
|---|---|---|
| R1 | F1 + F2 of 3 parts: 2/3 = 0.667 | L1 + L2: 2/2 = 1.000 |
| R2 | F4 + F5: 2/2 = 1.000 | L3 + L4: 2/2 = 1.000 |
| R3 | F6 of 2 parts: 1/2 = 0.500 | L5 + L6: 2/2 = 1.000 |

Fixed 512:

$$
PartialCov@10=\frac{0.667+1+0.5}{3}=\boxed{0.722}
$$

Layout-aware:

$$
PartialCov@10=\frac{1+1+1}{3}=\boxed{1.000}
$$

| Fixed 512 | Layout-aware |
|---|---|
| 72.2% | 100% |

**Interpretation:** Fixed 512 retrieved about 72% of the reference text, but only one reference in full. PartialCov is always at least Cov, because a fully covered reference contributes 1 to both.

> PartialCov is unrelated to `best_coverage` (the largest share of a reference inside a single chunk), which only drives the `CHUNKING_MISS` failure tag.

---

### Metric 9 — AllEv@10

**Question:** Did we fully cover every required reference?

$$
AllEv@10=
\begin{cases}
1 & \text{if all references are fully covered}\\
0 & \text{otherwise}
\end{cases}
$$

**Fixed 512**

| Reference | Fully covered? |
|---|---|
| R1 | No |
| R2 | Yes |
| R3 | No |

$$
AllEv@10=\boxed{0}
$$

**Layout-aware**

| Reference | Fully covered? |
|---|---|
| R1 | Yes |
| R2 | Yes |
| R3 | Yes |

$$
AllEv@10=\boxed{1}
$$

| Fixed 512 | Layout-aware |
|---|---|
| 0 | 1 |

**Interpretation:** Only layout-aware retrieved all required evidence under the full-reference coverage rule.

Averaged across queries, AllEv is the share of queries with every reference fully covered. In `finder-lab`, a query with `allev@10` below 1 is a failure and gets a failure tag.

---

## 5. Final comparison matrix

| Metric | Fixed 512 | Layout-aware | Winner |
|---|---|---|---|
| Recall@10 | 0.714 | 1.000 | Layout |
| Precision@10 | 0.500 | 0.600 | Layout |
| nDCG@10 | 0.790 | 0.984 | Layout |
| MRR@10 | 1.000 | 1.000 | Tie |
| Hit@10 | 1.000 | 1.000 | Tie |
| AP@10 (single-query MAP contribution) | 0.662 | 0.948 | Layout |
| Cov@10 | 0.333 | 1.000 | Layout |
| PartialCov@10 | 0.722 | 1.000 | Layout |
| AllEv@10 | 0 | 1 | Layout |

## 6. Which metrics to use for FinDER chunking comparisons

When comparing **fixed 512 vs layout-aware chunking**, organize the evaluation into groups.

| Priority | Metric | Reason |
|---|---|---|
| Primary | **PartialCov@k** | Both methods share the same reference-level ground truth; credits partial retrieval |
| Primary | **Cov@k** | Share of references retrieved in full |
| Primary | **AllEv@k** | Measures complete evidence retrieval per query |
| Supporting | nDCG@10 | Measures chunk ranking quality |
| Supporting | Recall@10 | Measures relevant chunk retrieval |
| Supporting | Precision@10 | Measures retrieval noise |
| Optional | MRR@10, Hit@10, MAP@10 | Additional ranking diagnostics |

Also compare at an **equal token budget**, such as 5,120 tokens. Ten layout-aware chunks may contain more or fewer tokens than ten fixed 512 chunks.

> **In `finder-lab`:** Stage 1 reports coverage at k = 5, 10, 20 and 50 (`uv run finder-lab report --table chunking`). `layout_hybrid` also adds enrichment headers and indexes `enriched_text`, so Stage 1 compares the two configured pipelines, not chunking alone. The equal-token-budget comparison is not implemented yet.

**Caveat:** 100% reference-text coverage is strict. A passage can contain the answer while missing some reference text, so read Cov and AllEv alongside PartialCov.

## 7. How `finder-lab` computes span coverage

The example above uses whole chunks as equal-sized parts. Real chunks have arbitrary boundaries and can overlap, so `finder-lab` works on source spans ([qrels.py](../src/finder_lab/evaluation/qrels.py)).

**Span union.** Each reference maps to a canonical span in its filing's `Filing.text`. Each retrieved chunk maps to its own `[start, end)` source range. coverage(R) is the length of the union of (chunk range ∩ R) over the top-k chunks, divided by the length of R.

Example: R1 spans source characters [0, 300). The retrieved chunks are F1 = [0, 100) and F2 = [80, 200).
- Their union is [0, 200). The overlap [80, 100) counts once.
- R1 partial coverage = 200 / 300 = 0.667; complete coverage = 0.
- If another retrieved chunk covers [180, 300), the union is [0, 300) and complete coverage = 1.
- Retrieving F1 again, or any chunk inside [0, 300) that adds no new characters, changes nothing.

**Definitions (per query, then averaged across queries):**
- PartialCov@k = Σ coverage(R) / number of references.
- Cov@k = (references with coverage(R) = 1) / number of references.
- AllEv@k = 1 if every reference has coverage(R) = 1, else 0.
- Because the prefixes of one ranked list are scored, all three are non-decreasing in k, and 0 ≤ Cov@k ≤ PartialCov@k ≤ 1.

**Normalization.** Lengths count alphanumeric "content characters", the same normalization the evidence mapper matches on. Whitespace, punctuation, `$` and `%` signs and Markdown table pipes are ignored. This means the gaps between blocks or table rows, which no chunk contains, can't block full coverage. If filing text isn't available, raw span characters are used instead (`coverage_basis: raw` in the summary).

**What counts toward coverage:**
- Only chunks from the reference's own filing, so identical text in another filing never matches.
- If the exact mapper found the reference text at several places in one filing, each place is an alternative occurrence and the best-covered one counts.
- Enrichment headers live only in `enriched_text` and never count.
- A later `layout_hybrid` table part repeats the table's unit line and header row (row labels, column headers, years, units). That prefix counts only after it is validated character-for-character against the filing text.
- A binary relevance label is never used to infer coverage.

**Unmapped references and edge cases:**
- References whose mapping failed (`unmapped`, `fuzzy_unreviewed`, `fuzzy_excluded`, `ambiguous`, `zero_length`) stay in the denominator with coverage 0. No offsets are inferred.
- They are counted in `qrels.references` in `summary.json` (`n_references`, `n_mapped`, `n_unmapped`, `mapping_failure_rate`, `mapping_failures_by_reason`). Per query, `reference_coverage` in `per_query.jsonl` lists each reference's status, failure reason and coverage at every k.
- A reference whose filing has no indexed chunks (`filing_not_indexed`) is mapped but scores 0.
- A query with no gold references gets no coverage metrics, which avoids division by zero. A span with no content characters is a `zero_length` failure.
- Chunk-level metrics keep excluding unmapped evidence from their denominators, as before. A query whose references all failed mapping scores 0 on coverage and is left out of the chunk-metric means.

**Mapping limitations:**
- Punctuation, signs and currency symbols are not part of the measured text.
- Ambiguous references (the same text in several filings) and unreviewed fuzzy matches score 0 by policy.
- Reviewed fuzzy matches use the mapper's anchor window, which only approximates the reference.
- Reference text under 20 normalized characters is left unmapped.
- Repeated text inside one filing is scored best-of-occurrences.

**Metric schema version.** Summaries carry `metric_schema` (`version: 2`, `coverage: span_union`).
- Version 1 (summaries without this field) counted a reference as covered when **any one** of its relevant chunks was in the top k. Under v1, Fixed 512 above would score Cov@10 = 1 and AllEv@10 = 1.
- `compare` and `report` exit with `MetricSchemaError` when any run isn't on v2, unless given `--allow-metric-schema-mismatch`.
