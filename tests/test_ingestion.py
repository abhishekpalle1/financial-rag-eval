"""Layout parsing, filing metadata and span-level evidence mapping on the synthetic corpus."""

from __future__ import annotations

import pytest
from conftest import FIXTURES, build_raw

from finder_lab.config import DatasetConfig, MappingConfig
from finder_lab.ingestion.archive import parse_archive, parse_member_name
from finder_lab.ingestion.edgar import TickerLookup, cover_page_metadata
from finder_lab.ingestion.evidence_mapping import EvidenceMapper, apply_reviews, normalize
from finder_lab.ingestion.finder_dataset import load_finder_records, parse_references
from finder_lab.ingestion.layout_parser import parse_document
from finder_lab.schemas import ElementType, MappingStatus


@pytest.fixture(scope="module")
def filings(tmp_path_factory):
    raw = tmp_path_factory.mktemp("raw")
    build_raw(raw)
    lookup = TickerLookup.from_file(raw / "company_tickers.json")
    return parse_archive(raw / "10-k.zip", DatasetConfig(), lookup)


@pytest.fixture(scope="module")
def mapper(filings):
    return EvidenceMapper(filings, MappingConfig(min_anchor_chars=20))


@pytest.fixture(scope="module")
def zorb_doc():
    path = FIXTURES / "filings" / "ZORB_10-K_2023.htm"
    return parse_document(path.read_text(encoding="utf-8"), path.name)


def test_layout_parser_sections_tables_footnotes(zorb_doc):
    names = [s.name for s in zorb_doc.sections]
    assert names[0] == "Item 1. Business"
    assert any(n.startswith("Item 1A") for n in names)
    assert any(n.startswith("Item 8") for n in names)
    tables = [b for b in zorb_doc.blocks if b.element_type == ElementType.TABLE]
    assert len(tables) == 1
    table = tables[0]
    assert table.unit_line == "(in millions, except per share data)"
    assert table.text.startswith(table.unit_line)
    assert "| Total revenues |" in table.text and "4,210" in table.text
    assert len(table.row_offsets) == 5
    assert table.section.startswith("Item 8")
    footnotes = [b for b in zorb_doc.blocks if b.element_type == ElementType.FOOTNOTE]
    assert len(footnotes) == 1 and footnotes[0].text.startswith("(1)")


def test_layout_parser_offsets_and_artifacts(zorb_doc):
    for b in zorb_doc.blocks:
        assert zorb_doc.text[b.start : b.end] == b.text
    for s in zorb_doc.sections:
        assert zorb_doc.text[s.start : s.end].startswith(s.name.split(".")[0])
    assert "Table of Contents" not in zorb_doc.text
    assert "\n12\n" not in zorb_doc.text  # bare page number stripped
    assert max(b.page or 1 for b in zorb_doc.blocks) == 2  # page break respected


def test_parse_plain_text_table():
    text = (
        "Item 7. MD&A\n\nRevenue grew strongly this year across both segments.\n\n"
        "(in thousands)\nProduct    2023    2022\nWidgets    1,200    1,100\nGadgets    800    700\n"
    )
    doc = parse_document(text, "x.txt")
    tables = [b for b in doc.blocks if b.element_type == ElementType.TABLE]
    assert tables and tables[0].unit_line == "(in thousands)"
    assert "| Widgets | 1,200 | 1,100 |" in tables[0].text


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("10-K/ZORB_10-K_2023.htm", {"ticker": "ZORB", "year": 2023}),
        ("brk.b-2021.html", {"ticker": "BRK.B", "year": 2021}),
        ("readme.txt", {}),
    ],
)
def test_parse_member_name(name, expected):
    assert parse_member_name(name, DatasetConfig().member_pattern) == expected


def test_cover_page_metadata(zorb_doc):
    meta = cover_page_metadata(zorb_doc.text)
    assert meta["fiscal_year"] == 2023
    assert meta["period_of_report"] == "2023-12-31"
    assert meta["ticker"] == "ZORB"


def test_parse_archive_metadata(filings):
    by_id = {f.filing_id: f for f in filings}
    assert sorted(by_id) == ["QNTX_2023", "VLTA_2023", "ZORB_2022", "ZORB_2023"]
    zorb = by_id["ZORB_2023"]
    assert zorb.ticker == "ZORB" and zorb.fiscal_year == 2023
    assert zorb.cik is not None and zorb.company
    assert len(zorb.content_hash) == 64


def test_parse_archive_is_deterministic(tmp_path, filings):
    build_raw(tmp_path)
    again = parse_archive(tmp_path / "10-k.zip", DatasetConfig(), TickerLookup.from_file(None))
    assert [f.content_hash for f in again] == [f.content_hash for f in filings]
    assert [f.filing_id for f in again] == [f.filing_id for f in filings]


def _refs():
    records = load_finder_records(FIXTURES / "finder_qa.jsonl")
    return {r["_id"]: parse_references(r["references"]) for r in records}


def test_evidence_mapping_statuses(mapper, filings):
    refs = _refs()
    by_id = {f.filing_id: f for f in filings}
    gold = {g.evidence_id: g for g in mapper.map_all(refs)}

    exact = gold["q0000002:0"]
    assert exact.mapping_status == MappingStatus.EXACT and exact.filing_id == "ZORB_2023"
    span = exact.source_spans[0]
    assert normalize(by_id["ZORB_2023"].text[span.start : span.end]) == normalize(refs["q0000002"][0])

    table_ref = gold["q0000001:0"]  # matches across Markdown table cells
    assert table_ref.mapping_status == MappingStatus.EXACT

    assert gold["q0000008:0"].mapping_status == MappingStatus.EXACT
    assert gold["q0000008:0"].filing_id == "QNTX_2023"

    fuzzy = gold["q0000012:0"]
    assert fuzzy.mapping_status == MappingStatus.FUZZY and fuzzy.filing_id == "QNTX_2023"
    assert 0.6 <= fuzzy.mapping_score < 1.0

    amb = gold["q0000011:0"]
    assert amb.mapping_status == MappingStatus.AMBIGUOUS
    assert sorted(amb.candidate_filing_ids) == ["ZORB_2022", "ZORB_2023"]

    assert gold["q0000013:0"].mapping_status == MappingStatus.UNMAPPED
    assert gold["q0000013:0"].source_spans == []
    assert {gold["q0000014:0"].mapping_status, gold["q0000014:1"].mapping_status} == {MappingStatus.EXACT}


def test_short_reference_is_unmapped(mapper):
    g = mapper.map_reference("qx", 0, "Net income 214")
    assert g.mapping_status == MappingStatus.UNMAPPED


def test_apply_reviews(mapper):
    g = mapper.map_reference("q0000012", 0, _refs()["q0000012"][0])
    accepted = apply_reviews([g], [{"evidence_id": g.evidence_id, "accept": True}])[0]
    rejected = apply_reviews([g], [{"evidence_id": g.evidence_id, "accept": False}])[0]
    assert accepted.reviewed and accepted.mapping_status == MappingStatus.FUZZY
    assert rejected.reviewed and rejected.mapping_status == MappingStatus.UNMAPPED
    assert g.reviewed is False  # original untouched
