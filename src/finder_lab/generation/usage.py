"""Token usage and cost accounting over ``finder_lab.llm.usage_record`` entries.

Only billable requests (sent to a paid API, not served from cache, not offline stand-ins) count
as paid calls and contribute tokens and cost. Each model is priced with its own rates:
input x input rate + output x output rate + thinking x thinking rate + other x other rate. Output
tokens exclude thinking tokens, so nothing is counted twice. Cost is ``None`` (unknown), never
zero, when any billable request lacks reported usage, its model has no configured price, or it
reports thinking/other tokens whose rate is not configured. Implicit context-caching discounts
are not modelled (all input tokens are priced at the full input rate: an upper bound).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from finder_lab.config import PricingConfig


def _sum(entries: Sequence[dict[str, Any]], key: str) -> int:
    return sum(e.get(key) or 0 for e in entries)


def summarize_usage(entries: Sequence[dict[str, Any]], pricing: PricingConfig) -> dict[str, Any]:
    billable = [e for e in entries if e.get("billable")]
    missing = [e for e in billable
               if e.get("input_tokens") is None or e.get("output_tokens") is None]
    unpriced = sorted({e["model"] for e in billable if e["model"] not in pricing.models})
    cost: float | None = 0.0
    if missing or unpriced:
        cost = None
    else:
        for e in billable:
            price = pricing.models[e["model"]]
            thinking = e.get("thinking_tokens") or 0
            other = e.get("other_tokens") or 0
            gaps = [kind for kind, n, rate in (
                ("thinking", thinking, price.thinking_per_1m_tokens),
                ("other", other, price.other_per_1m_tokens)) if n and rate is None]
            if gaps:
                unpriced += [f"{e['model']} ({kind} tokens)" for kind in gaps]
                cost = None
                break
            assert cost is not None
            cost += (e["input_tokens"] * price.input_per_1m_tokens
                     + e["output_tokens"] * price.output_per_1m_tokens
                     + thinking * (price.thinking_per_1m_tokens or 0.0)
                     + other * (price.other_per_1m_tokens or 0.0)) / 1e6
    return {
        "requests": len(entries),
        "paid_calls": len(billable),
        "cache_hits": sum(1 for e in entries if e.get("cached")),
        "failed_requests": sum(1 for e in entries if e.get("status", "ok") != "ok"),
        "input_tokens": _sum(billable, "input_tokens"),
        "output_tokens": _sum(billable, "output_tokens"),
        "thinking_tokens": _sum(billable, "thinking_tokens"),
        "other_tokens": _sum(billable, "other_tokens"),
        "missing_usage_calls": len(missing),
        "unpriced_models": sorted(set(unpriced)),
        "cost": None if cost is None else round(cost, 8),
    }
