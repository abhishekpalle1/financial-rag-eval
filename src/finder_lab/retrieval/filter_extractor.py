"""Query-time metadata filter extraction (Stage 3 arms: text_only / deterministic / llm_primary)."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

import yaml

from finder_lab.indexing.store import normalize_ticker
from finder_lab.llm import LLMClient, LLMError
from finder_lab.schemas import ElementType, FilterSpec

COMPANY_SUFFIXES = (
    "incorporated", "inc", "corporation", "corp", "company", "co", "ltd", "limited", "plc",
    "holdings", "holding", "group", "the", "lp", "llc", "sa", "nv", "ag", "de", "del",
)
# Tickers that are ordinary English words/abbreviations: only trusted when written as "$X" or "(X)".
AMBIGUOUS_TICKERS = frozenset(
    ["A", "ALL", "ARE", "BE", "BIG", "CAN", "CAT", "DAY", "DD", "DOW", "EL", "ESS", "FAST", "FOR", "GO", "HAS", "HD", "IT", "KEY", "KIM", "LOW", "MA", "MAR", "MO", "NOW", "ON", "ONE", "OR", "PEAK", "PH", "PM", "SO", "SEE", "T", "TAP", "TECH", "TEL", "TRUE", "UP", "USA", "V", "WELL", "WM", "WAT", "ZION", "FY", "EPS", "CEO", "CFO", "US", "UK", "EU", "GAAP"]
)
ALIAS_BLOCKLIST = frozenset(
    ["american", "general", "international", "national", "first", "united", "energy", "financial", "capital", "global", "technologies", "systems", "services", "resources", "industries"]
)

SECTION_HINTS: list[tuple[str, str]] = [
    (r"\brisk(s| factors?)\b", "Item 1A"),
    (r"\bcyber", "Item 1C"),
    (r"\blegal proceedings?|litigation|lawsuits?\b", "Item 3"),
    (r"\bproperties|facilities|headquarters\b", "Item 2"),
    (r"\bdividends?|share repurchases?|buybacks?|stock performance\b", "Item 5"),
    (r"\bmarket risk|interest rate risk|foreign (currency|exchange) risk\b", "Item 7A"),
    (r"\bmd&a|management.s discussion|liquidity|outlook|results of operations\b", "Item 7"),
    (r"\bbalance sheet|income statement|cash flow statement|footnotes?|segment\b", "Item 8"),
    (r"\binternal control|controls and procedures\b", "Item 9A"),
    (r"\bexecutive compensation|ceo pay\b", "Item 11"),
    (r"\bauditor|accountant fees\b", "Item 14"),
    (r"\bemployees|headcount|human capital|competitors?|competition|business model\b", "Item 1"),
]
NUMERIC_INTENT = re.compile(
    r"\b(how much|how many|total|amount|revenue|sales|income|margin|ratio|eps|percentage|"
    r"growth|cash|debt|expenses?|cost|capex|dividend per|share count|change in)\b|%|\$",
    re.I,
)
_YEAR = r"(?:19|20)\d{2}"
_RANGE = re.compile(rf"\b({_YEAR})\s*(?:-|–|—|to|through|thru)\s*(\d{{2}}|{_YEAR})\b", re.I)
_YEAR_RE = re.compile(rf"\b(?:fy\s?|fiscal\s+(?:year\s+)?)?({_YEAR})\b", re.I)
_FY_SHORT = re.compile(r"\bFY\s?'?(\d{2})\b", re.I)


def _strip_company(name: str) -> str:
    words = re.findall(r"[a-z0-9&]+", name.lower())
    while words and words[-1] in COMPANY_SUFFIXES:
        words.pop()
    while words and words[0] == "the":
        words.pop(0)
    return " ".join(words)


class AliasDictionary:
    """Lower-cased alias -> ticker map restricted to the corpus ticker universe."""

    def __init__(self, universe: Iterable[str]):
        self.universe = frozenset(t for t in (normalize_ticker(u) for u in universe) if t)
        self.aliases: dict[str, str] = {}
        self._pattern: re.Pattern[str] | None = None

    def add(self, alias: str, ticker: str) -> None:
        t = normalize_ticker(ticker)
        a = " ".join(re.findall(r"[a-z0-9&.']+", alias.lower()))
        if not t or t not in self.universe or len(a) < 3 or a in ALIAS_BLOCKLIST:
            return
        self.aliases.setdefault(a, t)
        self._pattern = None

    def add_company(self, title: str | None, ticker: str | None) -> None:
        if title and ticker:
            self.add(title, ticker)
            self.add(_strip_company(title), ticker)

    @classmethod
    def build(
        cls,
        companies: Iterable[tuple[str | None, str | None]],
        company_titles: dict[str, str] | None = None,
        aliases_path: str | Path | None = None,
    ) -> AliasDictionary:
        """``companies`` are (ticker, company name) pairs from the corpus (filings or chunks)."""
        companies = [(t, c) for t, c in companies if t]
        d = cls(t for t, _ in companies)
        for ticker, company in companies:
            d.add_company(company, ticker)
        for ticker, title in (company_titles or {}).items():
            d.add_company(title, ticker)
        if aliases_path and Path(aliases_path).exists():
            data = yaml.safe_load(Path(aliases_path).read_text(encoding="utf-8")) or {}
            for ticker, names in data.items():
                for name in names or []:
                    d.add(str(name), str(ticker))
        return d

    def find(self, text: str) -> list[tuple[str, str]]:
        """Longest-first alias matches as (alias, ticker), in order of appearance."""
        if not self.aliases:
            return []
        if self._pattern is None:
            alts = sorted(self.aliases, key=len, reverse=True)
            self._pattern = re.compile(
                r"(?<![a-z0-9])(" + "|".join(re.escape(a) for a in alts) + r")(?:'s)?(?![a-z0-9])"
            )
        norm = " ".join(re.findall(r"[a-z0-9&.']+", text.lower()))
        return [(m.group(1), self.aliases[m.group(1)]) for m in self._pattern.finditer(norm)]


def extract_years(text: str) -> list[int]:
    years: dict[int, None] = {}
    consumed: list[tuple[int, int]] = []
    for m in _RANGE.finditer(text):
        lo = int(m.group(1))
        hi_raw = m.group(2)
        hi = int(hi_raw) if len(hi_raw) == 4 else (lo // 100) * 100 + int(hi_raw)
        if lo <= hi <= lo + 10:
            years.update(dict.fromkeys(range(lo, hi + 1)))
            consumed.append(m.span())
    for m in _YEAR_RE.finditer(text):
        if not any(a <= m.start() < b for a, b in consumed):
            years[int(m.group(1))] = None
    for m in _FY_SHORT.finditer(text):
        years[2000 + int(m.group(1))] = None
    return sorted(years)


def section_hint(text: str) -> str | None:
    for pattern, hint in SECTION_HINTS:
        if re.search(pattern, text, re.I):
            return hint
    return None


def element_type_hint(text: str) -> ElementType | None:
    return ElementType.TABLE if NUMERIC_INTENT.search(text) else None


class FilterExtractor(Protocol):
    name: str

    def extract(self, query: str) -> FilterSpec: ...


class TextOnlyExtractor:
    name = "text_only"

    def extract(self, query: str) -> FilterSpec:
        return FilterSpec(source="text_only")


class DeterministicExtractor:
    name = "deterministic"

    def __init__(self, aliases: AliasDictionary, source: str = "deterministic"):
        self.aliases = aliases
        self.source = source

    def _tickers(self, query: str) -> tuple[list[str], bool]:
        """Returns (distinct tickers in order, any_weak) where weak = ambiguous bare ticker."""
        found: dict[str, bool] = {}
        for m in re.finditer(r"(\$|\()?\b([A-Z][A-Z.\-]{0,5})\b(\))?", query):
            t = normalize_ticker(m.group(2))
            if t not in self.aliases.universe:
                continue
            marked = bool(m.group(1) == "$" or (m.group(1) == "(" and m.group(3)))
            weak = t in AMBIGUOUS_TICKERS and not marked
            if weak and len(t) == 1:
                continue
            found[t] = found.get(t, True) and weak
        for _, t in self.aliases.find(query):
            found[t] = False
        return list(found), any(found.values())

    def extract(self, query: str) -> FilterSpec:
        tickers, weak = self._tickers(query)
        years = extract_years(query)
        if len(tickers) == 1:
            ticker, confidence = tickers[0], ("medium" if weak else "high")
        elif len(tickers) > 1:
            ticker, confidence = None, "low"
        else:
            ticker, confidence = None, ("medium" if years else "low")
        return FilterSpec(
            ticker=ticker,
            fiscal_years=years,
            section_hint=section_hint(query),
            element_type_hint=element_type_hint(query),
            confidence=confidence,
            source=self.source,
        )


LLM_FILTER_SCHEMA = {
    "type": "object",
    "properties": {
        "ticker": {"type": ["string", "null"]},
        "fiscal_years": {"type": "array", "items": {"type": "integer"}},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
    },
    "required": ["ticker", "fiscal_years", "confidence"],
}
LLM_FILTER_SYSTEM = (
    "You extract metadata filters for searching SEC 10-K filings. Return JSON with: ticker (the "
    "single US stock ticker of the company the question is about, or null if none or several), "
    "fiscal_years (4-digit fiscal years explicitly referenced; expand ranges; [] if none) and "
    "confidence (high only if the company is unambiguous). Never guess a ticker."
)


class LLMFilterExtractor:
    """Structured-output LLM extraction with step-up and validation against the ticker universe.

    Errors fall back to the deterministic extractor (recorded in ``FilterSpec.source``)."""

    name = "llm_primary"

    def __init__(
        self,
        primary: LLMClient,
        fallback: DeterministicExtractor,
        step_up: LLMClient | None = None,
        timeout_s: float = 10.0,
    ):
        self.primary = primary
        self.step_up = step_up
        self.fallback = fallback
        self.timeout_s = timeout_s
        self.last_latency_ms: float = 0.0

    def _ask(self, client: LLMClient, query: str) -> FilterSpec:
        raw = client.generate(
            f"Question: {query}", LLM_FILTER_SYSTEM, LLM_FILTER_SCHEMA, self.timeout_s
        )
        data = json.loads(re.sub(r"^```(?:json)?|```$", "", raw.strip()).strip())
        ticker = normalize_ticker(data.get("ticker"))
        confidence = data.get("confidence", "low")
        if confidence not in ("high", "medium", "low"):
            confidence = "low"
        if ticker and ticker not in self.fallback.aliases.universe:
            alias_hits = self.fallback.aliases.find(ticker)
            ticker = alias_hits[0][1] if alias_hits else None
            confidence = "low" if ticker is None else "medium"
        years = sorted(
            {int(y) for y in data.get("fiscal_years") or [] if 1990 <= int(y) <= 2100}
        )
        det = self.fallback.extract(query)
        return FilterSpec(
            ticker=ticker,
            fiscal_years=years,
            section_hint=det.section_hint,
            element_type_hint=det.element_type_hint,
            confidence=confidence,
            source=f"llm:{client.name}",
        )

    def extract(self, query: str) -> FilterSpec:
        t0 = time.perf_counter()
        try:
            spec = self._ask(self.primary, query)
            if spec.confidence == "medium" and self.step_up is not None:
                spec = self._ask(self.step_up, query)
        except (LLMError, ValueError, TypeError, KeyError) as exc:
            spec = None
            if self.step_up is not None:
                try:
                    spec = self._ask(self.step_up, query)
                except (LLMError, ValueError, TypeError, KeyError):
                    spec = None
            if spec is None:
                det = self.fallback.extract(query)
                spec = det.model_copy(
                    update={"source": f"llm_error->deterministic:{type(exc).__name__}"}
                )
        self.last_latency_ms = (time.perf_counter() - t0) * 1000
        return spec