"""Bounded retrieval/generation workflow:

    query -> retrieve -> rerank -> assess_evidence -> [generate | reformulate -> retrieve | abstain]

At most ``max_reformulations`` (spec: 2) retries; when evidence is still insufficient the
workflow routes deterministically to abstention. ``build_langgraph`` wraps the same node
functions in a LangGraph ``StateGraph`` when that optional dependency is installed.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from finder_lab.generation.generator import GroundedGenerator
from finder_lab.generation.prompts import reformulation_prompt
from finder_lab.generation.service import ServiceResult
from finder_lab.llm import LLMClient, LLMError
from finder_lab.retrieval.pipeline import RetrievalPipeline, RetrievalResult
from finder_lab.retrieval.splade import FINANCE_EXPANSIONS
from finder_lab.schemas import FilterSpec
from finder_lab.utils.tokenization import lexical_tokens

HARD_MAX_REFORMULATIONS = 2


@dataclass
class WorkflowState:
    question: str
    query: str
    spec: FilterSpec | None
    top_k: int
    attempts: int = 0
    retrieval: RetrievalResult | None = None
    sufficient: bool = False
    coverage: float = 0.0
    trace: list[str] = field(default_factory=list)
    reformulations: list[str] = field(default_factory=list)
    latency_ms: dict[str, float] = field(default_factory=dict)


def term_coverage(question: str, texts: list[str]) -> float:
    terms = list(dict.fromkeys(lexical_tokens(question)))
    if not terms:
        return 0.0
    ctx = frozenset(t for text in texts for t in lexical_tokens(text))
    return sum(t in ctx for t in terms) / len(terms)


def deterministic_reformulation(query: str, spec: FilterSpec | None, attempt: int) -> str:
    """Offline reformulation: expand finance acronyms, then add extracted metadata terms."""
    words = query.split()
    expanded = []
    for w in words:
        expanded.append(w)
        expanded.extend(FINANCE_EXPANSIONS.get(w.lower().strip("?,.()"), []))
    out = " ".join(expanded)
    if attempt >= 2 and spec is not None:
        extra = [spec.ticker or "", *(str(y) for y in spec.fiscal_years), spec.section_hint or ""]
        out = " ".join([out, *[e for e in extra if e]])
    return out


class BoundedWorkflow:
    def __init__(
        self,
        pipeline: RetrievalPipeline,
        generator: GroundedGenerator,
        reformulator: LLMClient | None = None,
        max_reformulations: int = 2,
        min_term_coverage: float = 0.5,
    ):
        self.pipeline = pipeline
        self.generator = generator
        self.reformulator = reformulator
        self.max_reformulations = min(max_reformulations, HARD_MAX_REFORMULATIONS)
        self.min_term_coverage = min_term_coverage

    def _timed(self, state: WorkflowState, name: str, t0: float) -> None:
        state.latency_ms[name] = state.latency_ms.get(name, 0.0) + (time.perf_counter() - t0) * 1000

    # --- nodes ------------------------------------------------------------------------------
    def retrieve(self, state: WorkflowState) -> WorkflowState:
        t0 = time.perf_counter()
        state.trace.append("retrieve")
        depth = max(state.top_k, self.generator.cfg.top_k)
        state.retrieval = self.pipeline.search(state.query, depth, state.spec)
        if self.pipeline.reranker is not None:
            state.trace.append("rerank")  # reranking runs inside the pipeline's second stage
        self._timed(state, "retrieve", t0)
        return state

    def assess_evidence(self, state: WorkflowState) -> WorkflowState:
        state.trace.append("assess_evidence")
        hits = state.retrieval.hits if state.retrieval else []
        store = self.pipeline.store
        texts = [store.chunks[store.pos[h.chunk_id]].text for h in hits[: state.top_k]]
        state.coverage = term_coverage(state.question, texts)
        top_ok = bool(hits) and hits[0].score >= self.generator.cfg.min_evidence_score
        state.sufficient = top_ok and state.coverage >= self.min_term_coverage
        return state

    def route(self, state: WorkflowState) -> str:
        if state.sufficient:
            return "generate"
        if state.attempts < self.max_reformulations:
            return "reformulate"
        return "abstain"

    def reformulate(self, state: WorkflowState) -> WorkflowState:
        t0 = time.perf_counter()
        state.trace.append("reformulate")
        state.attempts += 1
        new_query = None
        if self.reformulator is not None:
            try:
                new_query = self.reformulator.generate(
                    reformulation_prompt(state.question, state.attempts),
                    None,
                    None,
                    self.generator.cfg.llm.timeout_s,
                ).strip()
            except LLMError:
                new_query = None
        state.query = new_query or deterministic_reformulation(state.question, state.spec, state.attempts)
        state.reformulations.append(state.query)
        self._timed(state, "reformulate", t0)
        return state

    # --- driver -----------------------------------------------------------------------------
    def run(self, question: str, spec: FilterSpec | None = None, top_k: int = 5) -> ServiceResult:
        t_start = time.perf_counter()
        state = WorkflowState(question=question, query=question, spec=spec, top_k=top_k)
        max_steps = 3 * (self.max_reformulations + 1) + 2  # hard guard against cycles
        node = "retrieve"
        generation = None
        for _ in range(max_steps):
            if node == "retrieve":
                self.assess_evidence(self.retrieve(state))
                node = self.route(state)
            elif node == "reformulate":
                self.reformulate(state)
                node = "retrieve"
            elif node == "generate":
                state.trace.append("generate")
                generation = self.generator.generate(state.question, state.retrieval.hits, top_k)
                state.latency_ms["generate"] = generation.latency_ms
                break
            else:
                break
        if generation is None:
            state.trace.append("abstain")
            hits = state.retrieval.hits if state.retrieval else []
            generation = self.generator._abstain(
                "insufficient_evidence", [], False, time.perf_counter()
            )
            generation.context, _ = self._context(hits, top_k)
        assert state.retrieval is not None
        lat = {k: round(v, 3) for k, v in state.latency_ms.items()}
        lat["total"] = round((time.perf_counter() - t_start) * 1000, 3)
        return ServiceResult(
            question, state.retrieval, generation, lat, state.trace, state.reformulations
        )

    def _context(self, hits, top_k):
        from finder_lab.generation.prompts import build_context

        g = self.generator
        return build_context(hits, g.store, top_k, g.cfg.hydrate_neighbors, g.cfg.max_context_tokens, g.tok)


def build_langgraph(workflow: BoundedWorkflow) -> Any:  # pragma: no cover - optional dependency
    """Compile the same bounded graph with LangGraph (``pip install .[graph]``)."""
    from langgraph.graph import END, StateGraph

    def _retrieve(s: dict[str, Any]) -> dict[str, Any]:
        st = s["state"]
        workflow.assess_evidence(workflow.retrieve(st))
        return {"state": st}

    def _reformulate(s: dict[str, Any]) -> dict[str, Any]:
        return {"state": workflow.reformulate(s["state"])}

    def _generate(s: dict[str, Any]) -> dict[str, Any]:
        st = s["state"]
        st.trace.append("generate")
        return {"state": st, "generation": workflow.generator.generate(st.question, st.retrieval.hits, st.top_k)}

    def _abstain(s: dict[str, Any]) -> dict[str, Any]:
        st = s["state"]
        st.trace.append("abstain")
        return {"state": st, "generation": workflow.generator._abstain("insufficient_evidence", [], False, time.perf_counter())}

    g = StateGraph(dict)
    g.add_node("retrieve", _retrieve)
    g.add_node("reformulate", _reformulate)
    g.add_node("generate", _generate)
    g.add_node("abstain", _abstain)
    g.set_entry_point("retrieve")
    g.add_conditional_edges("retrieve", lambda s: workflow.route(s["state"]))
    g.add_edge("reformulate", "retrieve")
    g.add_edge("generate", END)
    g.add_edge("abstain", END)
    return g.compile()