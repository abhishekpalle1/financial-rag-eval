"""Phase 2 generation evaluation, offline: the shared judge (mocked responses only), local
supporting metrics, aggregation denominators, usage/cost accounting, caching, sampling and
rescoring. No test sends a request to a real model."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from conftest import REPO, SMOKE_CONFIG, write_config
from finder_lab.cli import llm_call_budget
from finder_lab.config import JudgeConfig, ModelPrice, PricingConfig, load_config
from finder_lab.evaluation.qrels import QueryQrels, ReferenceCoverage, SpanOccurrence
from finder_lab.evaluation.reporting import render_generation
from finder_lab.evaluation.runner import select_queries
from finder_lab.generation.answer_eval import (
    context_coverage,
    judge_reasons,
    judge_rows,
    metric_blocks,
    rescore_run,
)
from finder_lab.generation.judge import (
    GENERATION_EVAL_SCHEMA,
    JUDGE_PROMPT_VERSION,
    JUDGE_RESPONSE_SCHEMA,
    JUDGE_SYSTEM_PROMPT,
    AnswerJudge,
    build_judge,
    judge_cache_params,
)
from finder_lab.generation.usage import summarize_usage
from finder_lab.llm import LLMRateLimitError, LLMTimeoutError, ScriptedLLMClient, usage_record
from finder_lab.schemas import Query
from finder_lab.utils.io import read_jsonl, write_json, write_jsonl

J_CFG = JudgeConfig(enabled=True, provider="gemini", model="judge-model", timeout_s=5)
Q = "What was revenue growth from 2021 to 2023?"
REF = "Revenue increased from $100M in 2021 to $125M in 2023, representing 25% growth."
CTX = "[Ref ID: 1 | F | 2023]\nRevenue was $100 million in 2021 and $125 million in 2023."


def verdict(correct, *claims, reason="ok", unverifiable=(), review=False, **extra) -> str:
    out = [{"claim": c, "supported": s, "evidence_ids": ["Ref 1"] if s else []} for c, s in claims]
    return json.dumps({"correct": correct, "correctness_reason": reason,
                       "unverifiable_claims": list(unverifiable), "review_required": review,
                       **extra, "claims": out})


def scripted_judge(*responses, cfg: JudgeConfig = J_CFG, **kw):
    client = ScriptedLLMClient(list(responses), name="judge-model", **kw)
    return AnswerJudge(client, cfg), client


def sent(client: ScriptedLLMClient, i: int = -1) -> dict:
    prompt = client.calls[i]["prompt"]
    return json.loads(prompt[prompt.index("{"):])


# --- Answer Correctness -------------------------------------------------------------------------
# Mocked verdicts: these check the request/response contract and that each rubric rule is stated
# in the prompt, not the behaviour of a real judge model.

@pytest.mark.parametrize(
    ("answer", "correct", "unverifiable", "rubric"),
    [
        ("Revenue grew by 25% [Ref 1].", 1, [], "paraphrases"),
        ("Revenue grew by 30% [Ref 1].", 0, [], "calculations"),
        ("Revenue rose from $100B to $125B [Ref 1].", 0, [], "currency and scale"),
        ("Revenue rose from EUR 100M to EUR 125M [Ref 1].", 0, [], "currency and scale"),
        ("Revenue grew 25% from 2020 to 2022 [Ref 1].", 0, [], "fiscal years and periods"),
        ("Revenue fell by 25% [Ref 1].", 0, [], "direction of change"),
        ("Revenue rose 25 percentage points [Ref 1].", 0, [],
         "percentages versus percentage points"),
        ("Revenue rose from $0.1 billion to $0.125 billion (+25%) [Ref 1].", 1, [],
         "equivalent units"),
        ("Revenue increased [Ref 1].", 0, [], "material omission"),
        ("Revenue grew 25%, from $90M in 2021 [Ref 1].", 0, [], "contradicted material claim"),
        ("Revenue grew 25% because of acquisitions [Ref 1].", 1,
         ["Growth was caused by acquisitions."], "never return 0 only because the reference"),
    ],
)
def test_correctness_verdict_and_rubric(answer, correct, unverifiable, rubric):
    judge, client = scripted_judge(verdict(correct, (answer, True), unverifiable=unverifiable))
    res = judge.judge(Q, REF, answer, CTX)
    assert res.status == "ok" and res.correct == correct and len(client.calls) == 1
    assert res.unverifiable_claims == unverifiable and res.review_required is False
    assert sent(client) == {"question": Q, "reference_answer": REF, "generated_answer": answer,
                            "generation_context": CTX}
    assert client.calls[0]["system"] == JUDGE_SYSTEM_PROMPT and rubric in JUDGE_SYSTEM_PROMPT
    assert client.calls[0]["json_schema"] == JUDGE_RESPONSE_SCHEMA


def test_unverifiable_explanation_is_not_a_correctness_error(cfg):
    # The rubric example: 25% is right (reference + context); "acquisitions" is in neither.
    answer = "Revenue grew 25% because of acquisitions [Ref 1]."
    judge, client = scripted_judge(verdict(
        1, ("Revenue grew 25%.", True), ("Acquisitions caused the growth.", False),
        reason="25% growth matches the reference; the acquisitions explanation is unverifiable.",
        unverifiable=["Acquisitions caused the growth.", "acquisitions caused the growth"]))
    rows = [row("a")]
    rows[0]["answer"] = answer
    judge_rows(rows, judge, cfg)
    r = rows[0]
    assert len(client.calls) == 1  # one shared call: correctness + faithfulness
    assert r["answer_correct"] == 1 and r["faithfulness"] == 0.5
    assert r["unverifiable_claims"] == ["Acquisitions caused the growth."]  # deduplicated
    assert r["review_required"] is False and "unverifiable" in r["correctness_reason"]
    ac = metric_blocks(rows, cfg.generation.pricing)["answer_correctness"]
    assert ac["value"] == 1.0 and ac["n_with_unverifiable_claims"] == 1
    assert ac["n_review_required"] == 0
    assert "unverifiable_claims" not in r["judge"]  # stored once, at row level


def test_material_unverifiable_claim_is_flagged_for_review(cfg):
    rows = [row("a"), row("b")]
    judge, _ = scripted_judge(
        verdict(1, ("Revenue grew 25%.", True), ("Organic revenue was flat.", False),
                unverifiable=["Organic revenue was flat."], review=True),
        verdict(1, ("Revenue grew 25%.", True)))
    judge_rows(rows, judge, cfg)
    assert [r["review_required"] for r in rows] == [True, False]
    assert [r["answer_correct"] for r in rows] == [1, 1]  # the flag never changes the score
    ac = metric_blocks(rows, cfg.generation.pricing)["answer_correctness"]
    assert ac["value"] == 1.0 and ac["n_review_required"] == 1
    assert "materially affects the answer's conclusion" in JUDGE_SYSTEM_PROMPT


# --- Faithfulness -------------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("claims", "expected"),
    [
        ([("Revenue was $125M in 2023.", True), ("Revenue was $100M in 2021.", True)], 1.0),
        ([("Revenue increased 25%.", True), ("Acquisitions caused the increase.", False)], 0.5),
        ([("Revenue increased 25%.", True)], 1.0),  # valid calculation from context figures
        ([("Management expects continued growth.", False)], 0.0),  # unsupported qualitative claim
        ([("Revenue increased 25%.", True), ("revenue increased 25%", True)], 1.0),  # deduped
        ([("Revenue increased 25%.", True), ("Revenue increased 25%", False)], 0.0),  # conflict
        ([], None),  # no factual claims -> not applicable, never a perfect score
    ],
)
def test_faithfulness_computed_in_python(claims, expected):
    judge, _ = scripted_judge(verdict(1, *claims, faithfulness=0.99))  # model score is ignored
    res = judge.judge(Q, REF, "answer", CTX)
    assert res.status == "ok" and res.faithfulness == (expected if expected is None
                                                        else pytest.approx(expected))
    assert res.n_claims == len({c.lower().rstrip(".") for c, _ in claims})


def test_reference_is_not_faithfulness_evidence():
    # The reference states the 25% growth; the context does not. Correct but unfaithful.
    ctx = "[Ref ID: 1 | F | 2023]\nRevenue was $125 million in 2023."
    judge, client = scripted_judge(verdict(1, ("Revenue grew 25%.", False)))
    res = judge.judge(Q, REF, "Revenue grew 25% [Ref 1].", ctx)
    assert res.correct == 1 and res.faithfulness == 0.0
    payload = sent(client)
    assert payload["generation_context"] == ctx and "25%" not in payload["generation_context"]
    assert "Never use the reference_answer as evidence" in JUDGE_SYSTEM_PROMPT


# --- Judge integration --------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("response", "kind"),
    [
        ("not json", "invalid_json"),
        ('["a list"]', "schema_error"),
        ('{"correct": 1}', "schema_error"),  # missing fields
        (verdict(True), "schema_error"),  # booleans are not 0/1
        (verdict(2), "schema_error"),
        ('{"correct": 1, "correctness_reason": "r", "unverifiable_claims": [], '
         '"review_required": false, "claims": [{"claim": "c", "supported": "yes", '
         '"evidence_ids": []}]}', "schema_error"),
        ('{"correct": 1, "correctness_reason": "r", "claims": []}', "schema_error"),  # v1 shape
        (verdict(1, review="true"), "schema_error"),  # review_required must be a boolean
        (verdict(1, unverifiable_claims="x"), "schema_error"),  # must be a list
        (verdict(1, review=True), "schema_error"),  # review flag without an unverifiable claim
        (LLMTimeoutError("slow"), "timeout"),
        (LLMRateLimitError("429"), "rate_limited"),
    ],
)
def test_judge_failures_are_unscored_errors(response, kind):
    judge, client = scripted_judge(response, "unused second response")
    res = judge.judge(Q, REF, "Revenue grew 25%.", CTX)
    assert res.status == "error" and res.error == kind
    assert res.correct is None and res.faithfulness is None
    assert len(client.calls) == 1  # no automatic retry


def test_judge_accepts_fenced_json():
    judge, _ = scripted_judge("```json\n" + verdict(1, ("Revenue grew 25%.", True)) + "\n```")
    assert judge.judge(Q, REF, "a", CTX).faithfulness == 1.0


def test_judge_requires_explicit_config():
    assert build_judge(JudgeConfig()) is None  # disabled by default
    with pytest.raises(ValidationError, match="model must be set"):
        JudgeConfig(enabled=True, provider="gemini")


def test_judge_cache_hit_and_invalidation(tmp_path):
    inner = ScriptedLLMClient(lambda p: verdict(1, ("Revenue grew 25%.", True)), name="judge-model",
                              usage={"input_tokens": 100, "output_tokens": 20})
    judge = build_judge(J_CFG, cache_dir=tmp_path, client=inner)
    assert judge is not None
    for _ in range(2):
        assert judge.judge(Q, REF, "Revenue grew 25%.", CTX).correct == 1
    assert len(inner.calls) == 1
    first, hit = judge.client.usage_log
    assert first["billable"] and not first["cached"]
    assert hit["cached"] and not hit["billable"] and hit["input_tokens"] == 100

    judge.judge(Q, REF, "Revenue grew 25%.", CTX + " Extra.")  # different context
    judge.judge(Q, REF, "Revenue grew 26%.", CTX)  # different answer
    for changed in ({"model": "other-model"}, {"temperature": 0.5}, {"max_output_tokens": 64}):
        other = build_judge(J_CFG.model_copy(update=changed), cache_dir=tmp_path, client=inner)
        assert other is not None
        other.judge(Q, REF, "Revenue grew 25%.", CTX)
    assert len(inner.calls) == 6


def test_rubric_version_is_part_of_the_judge_cache_key(tmp_path):
    assert JUDGE_PROMPT_VERSION == J_CFG.prompt_version == "judge-v2"
    assert judge_cache_params(J_CFG)["prompt_version"] == "judge-v2"
    with pytest.raises(ValidationError):  # the code only implements the current rubric
        JudgeConfig(enabled=True, model="judge-model", prompt_version="judge-v1")
    inner = ScriptedLLMClient(lambda p: verdict(1), name="judge-model")
    # A judgment cached under the old rubric version must not be served under the new one.
    old_cfg = J_CFG.model_copy(update={"prompt_version": "judge-v1"})
    old = build_judge(old_cfg, cache_dir=tmp_path, client=inner)
    new = build_judge(J_CFG, cache_dir=tmp_path, client=inner)
    assert old is not None and new is not None
    old.judge(Q, REF, "Revenue grew 25%.", CTX)
    res = new.judge(Q, REF, "Revenue grew 25%.", CTX)
    assert res.status == "ok" and len(inner.calls) == 2
    assert not new.client.usage_log[-1]["cached"]
    new.judge(Q, REF, "Revenue grew 25%.", CTX)
    assert len(inner.calls) == 2 and new.client.usage_log[-1]["cached"]


def test_judge_errors_are_not_cached(tmp_path):
    inner = ScriptedLLMClient([LLMTimeoutError("slow"), verdict(1)], name="judge-model")
    judge = build_judge(J_CFG, cache_dir=tmp_path, client=inner)
    assert judge is not None
    assert judge.judge(Q, REF, "a", CTX).error == "timeout"
    assert judge.judge(Q, REF, "a", CTX).status == "ok"
    assert len(inner.calls) == 2


# --- Rows, aggregation and denominators ---------------------------------------------------------

def gen_call() -> dict:
    return {**usage_record("gen-model", billable=False), "role": "generation"}


def row(qid, outcome="answered", *, reason=None, error_kind=None, cited=1, aligned=1, gold=True,
        allev=1.0, cached=False, latency=100.0, ctx=CTX) -> dict:
    cites = None
    if outcome == "answered":
        cites = {"cited_refs": list(range(1, cited + 1)), "invalid_refs": [],
                 "aligned_refs": list(range(1, aligned + 1)), "n_cited": cited, "n_valid": cited,
                 "citation_alignment": aligned / cited if cited else None, "gold_mapped": gold}
    return {
        "query_id": qid, "query": Q, "quantitative": True, "metrics": {"allev@10": 1.0},
        "reference_answer": REF,
        "answer": "Revenue grew 25% [Ref 1]." if outcome == "answered" else "",
        "outcome": outcome, "abstained": outcome == "abstained", "abstain_reason": reason,
        "error_kind": error_kind, "context_text": ctx, "context_chunk_ids": ["c1"],
        "citation": cites, "service_latency_ms": {"total": latency}, "generation_cached": cached,
        "context_coverage": {"partialcov": allev, "cov": allev, "allev": allev, "n_references": 1,
                             "n_unmapped": 0},
        "llm_calls": [gen_call()],
    }


@pytest.fixture(scope="module")
def cfg():
    return load_config(SMOKE_CONFIG, {"generation": {"judge": {"provider": "gemini",
                                                                "model": "judge-model"}}})


def test_aggregation_denominators(cfg):
    rows = [
        row("a", cited=2, aligned=1, latency=10.0),
        row("b", latency=20.0),
        row("c", cited=0, latency=30.0),
        row("d", gold=False, cached=True),
        row("e", "abstained", reason="insufficient_evidence", allev=0.0, latency=40.0),
        row("f", "generation_error", reason="llm_timeout", error_kind="timeout", latency=50.0),
        row("g", "abstained", reason="model_refusal", latency=60.0),
    ]
    judge, client = scripted_judge(
        verdict(1, ("x", True), ("y", True)), verdict(0, ("x", True), ("z", False)), verdict(1),
        "not json")
    judge_rows(rows, judge, cfg)
    assert len(client.calls) == 4  # answered rows only, one request each
    assert [r["judge_status"] for r in rows] == ["ok"] * 3 + ["error"] + ["not_applicable"] * 3
    assert [r["answer_correct"] for r in rows] == [1, 0, 1, None, 0, 0, 0]
    b = metric_blocks(rows, cfg.generation.pricing)

    ac = b["answer_correctness"]
    assert (ac["n_eligible"], ac["n_scored"], ac["n_correct"]) == (7, 6, 2)
    assert ac["n_unscored_judge_failure"] == 1 and ac["n_zero_abstained"] == 2
    assert ac["n_zero_generation_error"] == 1
    assert ac["value"] == pytest.approx(2 / 6) and ac["answered_only"] == pytest.approx(2 / 3)
    assert ac["lower_bound"] == pytest.approx(2 / 7) and ac["upper_bound"] == pytest.approx(3 / 7)

    fb = b["faithfulness"]
    assert fb["value"] == pytest.approx(0.75)  # mean(1.0, 0.5); no-claim answer excluded
    counts = (fb["n_defined"], fb["n_no_claims"], fb["n_unjudged"], fb["n_not_applicable"])
    assert counts == (2, 1, 1, 3)

    ca = b["citation_alignment"]
    assert ca["value"] == pytest.approx(0.75)  # mean(1/2, 1/1)
    counts = (ca["n_answered"], ca["n_eligible"], ca["n_uncited"], ca["n_no_gold_mapping"])
    assert counts == (4, 2, 1, 1)

    assert b["abstention"] == {"rate": pytest.approx(2 / 7), "n_abstained": 2,
                               "reasons": {"insufficient_evidence": 1, "model_refusal": 1}}
    err = b["errors"]
    assert err["rate"] == pytest.approx(1 / 7) and err["generation_by_kind"] == {"timeout": 1}
    assert err["n_judge_errors"] == 1 and err["judge_by_kind"] == {"invalid_json": 1}
    assert b["judge"]["success_rate"] == pytest.approx(3 / 4) and b["judge"]["complete"] is False
    assert b["context_coverage"]["allev"] == pytest.approx(6 / 7)
    assert b["latency_ms"]["n_excluded_cache_hits"] == 1 and b["latency_ms"]["n_measured"] == 6
    assert b["usage"]["total"]["paid_calls"] == 0 and b["usage"]["total"]["requests"] == 11
    assert any("incomplete judging: 1/4" in r for r in judge_reasons(cfg, b))

    judge_rows(rows, scripted_judge(*[verdict(1)] * 4)[0], cfg)  # rescoring replaces judgments
    assert sum(e["role"] == "judge" for r in rows for e in r["llm_calls"]) == 4


def test_disabled_judge_leaves_correctness_unscored(cfg):
    rows = [row("a"), row("b", "abstained", reason="no_evidence")]
    judge_rows(rows, None, cfg)
    b = metric_blocks(rows, cfg.generation.pricing)
    assert rows[0]["judge_status"] == "disabled" and b["answer_correctness"]["value"] is None
    assert b["faithfulness"]["value"] is None
    disabled = load_config(SMOKE_CONFIG, {"generation": {"judge": {"enabled": False}}})
    assert any("judge disabled" in r for r in judge_reasons(disabled, b))


def test_judge_sees_only_the_truncated_context(cfg):
    trimmed = "[Ref ID: 1 | F | 2023]\nRevenue was $100 million in 2021."  # 2023 figure trimmed
    rows = [row("a", ctx=trimmed)]
    judge, client = scripted_judge(verdict(0, ("Revenue grew 25%.", False)))
    judge_rows(rows, judge, cfg)
    assert sent(client)["generation_context"] == trimmed
    assert rows[0]["faithfulness"] == 0.0


def test_context_coverage_after_truncation():
    occ = SpanOccurrence(0, 10, 10, {"a": [(0, 5)], "b": [(5, 10)]})
    qq = QueryQrels("q", references=[
        ReferenceCoverage("e1", "F", "exact", occurrences=[occ]),
        ReferenceCoverage("e2", "F", "unmapped", failure_reason="span_not_found"),
    ])
    trimmed = context_coverage(qq, ["a"])  # neighbour "b" was hydrated but trimmed away
    assert trimmed["partialcov"] == pytest.approx(0.25) and trimmed["cov"] == 0.0
    assert trimmed["allev"] == 0.0 and trimmed["n_unmapped"] == 1
    full = context_coverage(qq, ["a", "b"])
    assert full["partialcov"] == pytest.approx(0.5) and full["allev"] == 0.0  # unmapped counts 0
    assert context_coverage(QueryQrels("q"), ["a"])["allev"] is None


# --- Usage and cost -----------------------------------------------------------------------------

def billed(model="m", inp=1000, out=500, other=None, thinking=None) -> dict:
    return usage_record(model, billable=True, input_tokens=inp, output_tokens=out,
                        other_tokens=other, thinking_tokens=thinking)


def test_cost_known_only_with_usage_and_prices():
    pricing = PricingConfig(models={"m": ModelPrice(input_per_1m_tokens=1.0,
                                                    output_per_1m_tokens=2.0)})
    priced = summarize_usage([billed(), billed()], pricing)
    assert priced["cost"] == pytest.approx(0.004) and priced["paid_calls"] == 2
    missing = summarize_usage([billed(inp=None)], pricing)
    assert missing["cost"] is None and missing["missing_usage_calls"] == 1
    unpriced = summarize_usage([billed(model="x")], pricing)
    assert unpriced["cost"] is None and unpriced["unpriced_models"] == ["x"]
    assert summarize_usage([billed(other=300)], pricing)["cost"] is None  # no rate for "other"
    no_rate = summarize_usage([billed(thinking=300)], pricing)  # thinking billed, rate unknown
    assert no_rate["cost"] is None and no_rate["unpriced_models"] == ["m (thinking tokens)"]
    assert summarize_usage([billed()], PricingConfig())["cost"] is None  # never reported as 0
    hit = {**billed(), "billable": False, "cached": True}
    cached = summarize_usage([hit], pricing)
    assert cached["cost"] == 0.0 and cached["paid_calls"] == 0 and cached["cache_hits"] == 1
    legacy = {k: v for k, v in billed().items() if k != "thinking_tokens"}  # pre-v2 usage log
    assert summarize_usage([legacy], pricing)["cost"] == pytest.approx(0.002)


BASELINE = REPO / "configs" / "generation" / "rag_baseline.yaml"


def test_phase2_baseline_models_budget_and_pricing():
    cfg = load_config(BASELINE)
    g = cfg.generation
    assert (g.llm.provider, g.llm.model) == ("gemini", "gemini-3.5-flash-lite")
    assert (g.judge.provider, g.judge.model) == ("gemini", "gemini-3.1-flash-lite")
    assert g.judge.enabled and g.judge.prompt_version == "judge-v2" and g.judge.cache and g.cache
    assert g.workflow == "single_pass" and cfg.filter.mode.value == "deterministic"
    assert llm_call_budget(cfg, 2) == {"filter": 0, "generation": 1, "judge": 1,
                                       "supporting_metrics": 0}
    # Generator and judge stay independently configurable.
    other = load_config(BASELINE, {"generation": {"judge": {"model": "judge-x"}}})
    assert other.generation.llm.model == "gemini-3.5-flash-lite"
    assert other.generation.judge.model == "judge-x"

    p = g.pricing
    assert "aistudio.google.com/docs/pricing" in (p.source or "") and "2026-12-30" in p.source
    gen, jud = p.models["gemini-3.5-flash-lite"], p.models["gemini-3.1-flash-lite"]
    assert (gen.input_per_1m_tokens, gen.output_per_1m_tokens, gen.thinking_per_1m_tokens) == (
        0.30, 2.50, 2.50)
    assert (jud.input_per_1m_tokens, jud.output_per_1m_tokens, jud.thinking_per_1m_tokens) == (
        0.25, 1.50, 1.50)
    calls = [{**billed("gemini-3.5-flash-lite", 1000, 200, thinking=300), "role": "generation"},
             {**billed("gemini-3.1-flash-lite", 2000, 400, thinking=100), "role": "judge"}]
    rows = [{**row("a"), "llm_calls": calls}]
    usage = metric_blocks(rows, p)["usage"]
    # generator: 1000*0.30 + 200*2.50 + 300*2.50; judge: 2000*0.25 + 400*1.50 + 100*1.50 (per 1M)
    assert usage["by_role"]["generation"]["cost"] == pytest.approx(0.00155)
    assert usage["by_role"]["judge"]["cost"] == pytest.approx(0.00125)
    assert usage["total"]["cost"] == pytest.approx(0.0028)
    assert usage["total"]["thinking_tokens"] == 400 and usage["total"]["output_tokens"] == 600
    assert usage["pricing_source"] == p.source


# --- Sampling and rescoring ---------------------------------------------------------------------

def test_sampling_is_reproducible_and_stratified():
    queries = [Query(query_id=f"q{i:02d}", text=f"Question {i}?", reasoning=i < 5)
               for i in range(20)]
    splits = {"dev": [q.query_id for q in queries]}
    ov = {"evaluation": {"max_queries": 8, "subset_seed": 7, "stratify": True}}
    a = select_queries(load_config(SMOKE_CONFIG, ov), queries, splits, "dev")
    b = select_queries(load_config(SMOKE_CONFIG, ov), queries, splits, "dev")
    assert [q.query_id for q in a] == [q.query_id for q in b] and a.meta == b.meta
    assert a.meta["strata_selected"] == {"qualitative": 6, "quantitative": 2}
    assert a.meta["strata_population"] == {"qualitative": 15, "quantitative": 5}
    assert a.meta["sampled"] and a.meta["seed"] == 7 and a.meta["population"] == 20
    ov["evaluation"]["subset_seed"] = 8
    c = select_queries(load_config(SMOKE_CONFIG, ov), queries, splits, "dev")
    assert c.meta["query_ids_hash"] != a.meta["query_ids_hash"]


def test_rescore_saved_generations_without_regenerating(tmp_path: Path):
    cfg = load_config(write_config(tmp_path))
    src = tmp_path / "runs" / "src"
    src.mkdir(parents=True)
    old_judge = {"enabled": True, "provider": "gemini", "model": "judge-model",
                 "prompt_version": "judge-v1"}
    write_json(src / "summary.json", {
        "run_id": "src", "phase": 2, "split": "dev",
        "generation_eval_schema": {**GENERATION_EVAL_SCHEMA, "judge_prompt_version": "judge-v1"},
        "models": {"generation": {"model": "gen-model"}, "judge": old_judge}, "sample": None,
        "pipeline_non_reportable_reasons": []})
    write_json(src / "run.json", {"corpus_hash": "c", "split_hash": "s"})
    old_row = {**row("a"), "judge_status": "ok", "answer_correct": 0,
               "correctness_reason": "judge-v1: unsupported additional claim"}
    write_jsonl(src / "per_query.jsonl", [old_row, row("b", "abstained", reason="no_evidence")])
    judge, client = scripted_judge(verdict(1, ("Revenue grew 25%.", True)))
    out = rescore_run(cfg, src, judge)
    assert len(client.calls) == 1 and out["rescored_from"] == "src"
    assert out["answer_correctness"]["value"] == 0.5 and out["faithfulness"]["value"] == 1.0
    assert out["usage"]["by_role"]["generation"]["requests"] == 2  # carried over, not re-run
    assert out["models"]["generation"] == {"model": "gen-model"}  # the saved generations
    assert out["models"]["judge"]["prompt_version"] == "judge-v2"
    assert out["generation_eval_schema"]["judge_prompt_version"] == "judge-v2"
    assert read_jsonl(src / "per_query.jsonl")[0]["answer_correct"] == 0  # source untouched

    write_json(src / "summary.json", {"run_id": "old", "phase": 2, "split": "dev"})
    with pytest.raises(ValueError, match="schema"):
        rescore_run(cfg, src, judge)


def test_generation_report_flags_mixed_judge_rubrics():
    def summary(run_id: str, rubric: str) -> dict:
        return {"run_id": run_id, "phase": 2, "split": "dev", "reportable": True,
                "generation_eval_schema": GENERATION_EVAL_SCHEMA,
                "models": {"judge": {"enabled": True, "prompt_version": rubric}},
                "slices": {"all": {"n_queries": 3, "metrics": {"answer_correctness": 0.5}}}}

    same = render_generation([summary("r1", "judge-v2"), summary("r2", "judge-v2")])
    assert "| Judge rubric | judge-v2 | judge-v2 |" in same and "not comparable" not in same
    mixed = render_generation([summary("r1", "judge-v1"), summary("r2", "judge-v2")])
    assert "Judge rubric versions differ (judge-v1, judge-v2)" in mixed
