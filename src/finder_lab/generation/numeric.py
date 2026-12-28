"""Deterministic numeric extraction and tolerance checks (e.g. +/-1% or exact dollar match)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from finder_lab.generation.citations import strip_citations

SCALES = {
    "thousand": 1e3, "thousands": 1e3, "k": 1e3,
    "million": 1e6, "millions": 1e6, "mm": 1e6, "m": 1e6, "mn": 1e6,
    "billion": 1e9, "billions": 1e9, "bn": 1e9, "b": 1e9,
    "trillion": 1e12, "trillions": 1e12, "tn": 1e12,
}
NUMBER_RE = re.compile(
    r"(?P<neg>-|\u2212|\()?\s*(?P<cur>\$|USD\s?)?\s*"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"\s*(?P<close>\))?\s*(?P<pct>%|percent\b)?"
    r"\s*(?P<scale>thousands?|millions?|billions?|trillions?|bn|mm|mn|tn|[kmb]\b)?",
    re.I,
)


@dataclass(frozen=True)
class NumberMention:
    value: float  # scale applied
    raw: str
    percent: bool
    currency: bool
    base: float  # value before scale words


def extract_numbers(text: str, drop_years: bool = True) -> list[NumberMention]:
    out = []
    for m in NUMBER_RE.finditer(strip_citations(text)):
        base = float(m.group("num").replace(",", ""))
        neg = m.group("neg") in ("-", "\u2212") or (m.group("neg") == "(" and m.group("close"))
        pct = bool(m.group("pct"))
        scale_word = (m.group("scale") or "").lower()
        scale = SCALES.get(scale_word, 1.0)
        is_year = (
            drop_years and not pct and not m.group("cur") and not scale_word
            and "," not in m.group("num") and "." not in m.group("num") and 1900 <= base <= 2100
        )
        if is_year:
            continue
        sign = -1.0 if neg else 1.0
        out.append(NumberMention(sign * base * scale, m.group(0).strip(), pct, bool(m.group("cur")), sign * base))
    return out


def close(a: float, b: float, rel_tol: float, abs_tol: float) -> bool:
    return math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol)


def _candidates(m: NumberMention) -> list[float]:
    """Scale-insensitive comparison: "$1.2 billion" ~ "1,200" (in millions) ~ "1200000000"."""
    vals = [m.value, m.base]
    if not m.percent:
        for scale in (1e3, 1e6, 1e9):
            v = m.value / scale
            # only clean rescalings (4,210,000,000 -> 4,210); 99,999 -> 99.999 must not match 100
            if abs(v * 10 - round(v * 10)) < 1e-6:
                vals.append(v)
    return vals


def numeric_check(
    answer: str, gold_answer: str, rel_tol: float = 0.01, abs_tol: float = 0.0, match: str = "last"
) -> dict[str, object] | None:
    """Compare the gold target number (last number in the gold answer) to the answer's numbers.
    Returns None when the gold answer has no number (not a numeric item)."""
    gold_nums = extract_numbers(gold_answer)
    if not gold_nums:
        return None
    target = gold_nums[-1]
    ans = extract_numbers(answer)
    pool = ans if match == "any" else ans[-1:]
    best: tuple[float, NumberMention] | None = None
    for a in pool:
        for va in _candidates(a):
            for vg in _candidates(target):
                if vg == 0 and va == 0:
                    err = 0.0
                elif vg == 0:
                    continue
                else:
                    err = abs(va - vg) / abs(vg)
                if best is None or err < best[0]:
                    best = (err, a)
    ok = best is not None and (best[0] <= rel_tol or (abs_tol > 0 and abs(best[1].value - target.value) <= abs_tol))
    return {
        "gold_value": target.value,
        "gold_raw": target.raw,
        "answer_raw": best[1].raw if best else None,
        "rel_error": best[0] if best else None,
        "ok": bool(ok),
    }


def unsupported_numbers(answer: str, context_text: str, rel_tol: float = 0.01) -> list[str]:
    """Answer numbers with no close match in the context: candidates for ungrounded extrapolation
    (computed values are also listed and must be reviewed against the cited inputs)."""
    ctx_vals = [v for m in extract_numbers(context_text) for v in _candidates(m)]
    out = []
    for a in extract_numbers(answer):
        if not any(close(va, vc, rel_tol, 0.0) for va in _candidates(a) for vc in ctx_vals):
            out.append(a.raw)
    return out