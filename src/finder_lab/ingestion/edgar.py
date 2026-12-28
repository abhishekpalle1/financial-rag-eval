"""Deterministic filing metadata from SEC EDGAR (no LLM calls).

Pass A (file level) joins local copies of ``company_tickers.json`` and
``submissions/CIK##########.json``. Fetching those files is a separate, network-gated step that
requires a descriptive ``SEC_USER_AGENT`` header, per SEC fair-access rules.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from finder_lab.utils.env import require_env, require_network

_FY_RE = re.compile(
    r"for\s+the\s+(?:fiscal\s+)?year\s+ended:?\s+([A-Za-z]+)\s+(\d{1,2}),?\s+((?:19|20)\d{2})",
    re.IGNORECASE,
)
_CIK_RE = re.compile(r"Central\s+Index\s+Key[:\s]+(\d{4,10})", re.IGNORECASE)
_SYMBOL_RE = re.compile(r"Trading\s+Symbol", re.IGNORECASE)
_SYMBOL_TOKEN_RE = re.compile(r"\b([A-Z]{1,5}(?:\.[A-Z])?)\b")
_NOT_SYMBOLS = {
    "NYSE", "NASDAQ", "LLC", "INC", "THE", "USD", "PAR", "VALUE", "EACH", "CLASS", "NAME",
    "ON", "OF", "A", "B", "N", "I", "II", "LP", "PLC", "CO", "CORP", "NA",
}


def normalize_cik(cik: str | int) -> str:
    return str(int(str(cik).strip())).zfill(10)


@dataclass(frozen=True)
class CompanyInfo:
    ticker: str
    cik: str
    title: str


class TickerLookup:
    """Ticker <-> CIK lookup built from SEC ``company_tickers.json``."""

    def __init__(self, companies: list[CompanyInfo]):
        self.by_ticker = {c.ticker.upper(): c for c in companies}
        self.by_cik: dict[str, CompanyInfo] = {}
        for c in companies:
            self.by_cik.setdefault(c.cik, c)

    @classmethod
    def from_file(cls, path: str | Path | None) -> TickerLookup:
        if path is None or not Path(path).exists():
            return cls([])
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        rows = data.values() if isinstance(data, dict) else data
        companies = [
            CompanyInfo(
                ticker=str(r["ticker"]).upper(),
                cik=normalize_cik(r["cik_str"]),
                title=str(r.get("title", "")),
            )
            for r in rows
        ]
        return cls(companies)

    def get(self, ticker: str | None) -> CompanyInfo | None:
        if not ticker:
            return None
        t = ticker.upper()
        return self.by_ticker.get(t) or self.by_ticker.get(t.replace(".", "-"))


@dataclass(frozen=True)
class SubmissionFiling:
    form: str
    report_date: str | None
    filing_date: str | None
    accession_no: str | None


def load_10k_submissions(submissions_dir: str | Path | None, cik: str) -> list[SubmissionFiling]:
    if submissions_dir is None:
        return []
    path = Path(submissions_dir) / f"CIK{normalize_cik(cik)}.json"
    if not path.exists():
        return []
    recent = json.loads(path.read_text(encoding="utf-8")).get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    out = []
    for i, form in enumerate(forms):
        if form not in ("10-K", "10-K405", "10-KT"):
            continue
        out.append(
            SubmissionFiling(
                form=form,
                report_date=(recent.get("reportDate") or [None] * len(forms))[i] or None,
                filing_date=(recent.get("filingDate") or [None] * len(forms))[i] or None,
                accession_no=(recent.get("accessionNumber") or [None] * len(forms))[i] or None,
            )
        )
    return out


def pick_submission(
    filings: list[SubmissionFiling], fiscal_year: int | None
) -> SubmissionFiling | None:
    if not filings:
        return None
    if fiscal_year is not None:
        for f in filings:
            if f.report_date and int(f.report_date[:4]) == fiscal_year:
                return f
        return None
    return filings[0]


_MONTHS = {
    m: i + 1
    for i, m in enumerate(
        ["january", "february", "march", "april", "may", "june", "july", "august",
         "september", "october", "november", "december"]
    )
}


def cover_page_metadata(text: str, head_chars: int = 20000) -> dict[str, str | int | None]:
    """Regex fallback over the cover page: fiscal year end, CIK and trading symbol."""
    head = text[:head_chars]
    out: dict[str, str | int | None] = {"fiscal_year": None, "period_of_report": None,
                                        "cik": None, "ticker": None}
    m = _FY_RE.search(head)
    if m:
        month = _MONTHS.get(m.group(1).lower())
        year = int(m.group(3))
        out["fiscal_year"] = year
        if month:
            out["period_of_report"] = f"{year:04d}-{month:02d}-{int(m.group(2)):02d}"
    m = _CIK_RE.search(head)
    if m:
        out["cik"] = normalize_cik(m.group(1))
    m = _SYMBOL_RE.search(head)
    if m:
        window = head[m.end() : m.end() + 400]
        for tok in _SYMBOL_TOKEN_RE.findall(window):
            if tok not in _NOT_SYMBOLS:
                out["ticker"] = tok
                break
    return out


def fetch_sec_json(url: str, out_path: str | Path) -> Path:  # pragma: no cover - network
    """Download one SEC JSON document (network-gated; requires ``SEC_USER_AGENT``)."""
    require_network("SEC EDGAR metadata download")
    user_agent = require_env("SEC_USER_AGENT", "SEC EDGAR access (e.g. 'Name email@example.com')")
    import urllib.request

    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = resp.read()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(payload)
    return out_path


def download_edgar_metadata(
    ciks: list[str], tickers_path: str | Path, submissions_dir: str | Path
) -> None:  # pragma: no cover - network
    fetch_sec_json("https://www.sec.gov/files/company_tickers.json", tickers_path)
    for cik in sorted(set(ciks)):
        fetch_sec_json(
            f"https://data.sec.gov/submissions/CIK{normalize_cik(cik)}.json",
            Path(submissions_dir) / f"CIK{normalize_cik(cik)}.json",
        )