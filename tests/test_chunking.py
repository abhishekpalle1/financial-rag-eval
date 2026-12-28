"""Fixed and layout-hybrid chunking: offsets, determinism, table atomicity and enrichment."""

from __future__ import annotations

import pytest
from conftest import FIXTURES

from finder_lab.chunking.base import chunk_manifest_hash, write_chunks, load_chunks
from finder_lab.chunking.fixed import FixedTokenChunker
from finder_lab.chunking.layout_hybrid import LayoutHybridChunker
from finder_lab.config import LayoutChunkConfig
from finder_lab.ingestion.layout_parser import parse_document
from finder_lab.schemas import ElementType, Filing
from finder_lab.utils.hashing import sha256_text


def make_filing(content: str, name: str = "TEST_10-K_2023.htm", ticker: str = "TEST") -> Filing:
    doc = parse_document(content, name)
    return Filing(
        filing_id=f"{ticker}_2023", ticker=ticker, cik="0000000001", fiscal_year=2023,
        company="Test Corp", source_path=name, text=doc.text, sections=doc.sections,
        tables=doc.tables, blocks=doc.blocks, content_hash=sha256_text(doc.text),
    )


@pytest.fixture(scope="module")
def zorb():
    path = FIXTURES / "filings" / "ZORB_10-K_2023.htm"
    return make_filing(path.read_text(encoding="utf-8"), path.name, "ZORB")


SMALL = LayoutChunkConfig(prose_min_tokens=40, prose_max_tokens=80, overlap_ratio=0.12, table_max_tokens=120)


def big_table_filing(n_rows: int = 30) -> Filing:
    rows = "".join(
        f"<tr><td>Line item number {i}</td><td>{1000 + i:,}</td><td>{900 + i:,}</td></tr>" for i in range(n_rows)
    )
    html = (
        "<h2>Item 8. Financial Statements</h2><p>(in millions)</p>"
        f"<table><tr><td></td><td>2023</td><td>2022</td></tr>{rows}</table>"
        "<p>Closing narrative paragraph about the statements above and their preparation.</p>"
    )
    return make_filing(html)


@pytest.mark.parametrize(
    "chunker",
    [FixedTokenChunker(size=60, overlap=8), LayoutHybridChunker(SMALL)],
    ids=["fixed", "layout_hybrid"],
)
def test_offsets_match_source_text(zorb, chunker):
    chunks = chunker.chunk_filing(zorb)
    assert chunks
    for c in chunks:
        if c.metadata.get("table_parts", 1) == 1:
            assert c.text == zorb.text[c.start : c.end]
        assert c.chunk_id.startswith("ZORB_2023#")
        assert c.metadata["ticker"] == "ZORB" and c.metadata["filing_year"] == 2023
    assert len({c.chunk_id for c in chunks}) == len(chunks)


@pytest.mark.parametrize("chunker_cls", [FixedTokenChunker, LayoutHybridChunker])
def test_chunk_ids_deterministic(zorb, chunker_cls):
    a = chunker_cls().chunk_filing(zorb)
    b = chunker_cls().chunk_filing(zorb)
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]
    assert chunk_manifest_hash(a) == chunk_manifest_hash(b)


def test_fixed_window_overlap(zorb):
    chunks = FixedTokenChunker(size=60, overlap=8).chunk_filing(zorb)
    assert len(chunks) > 2
    for a, b in zip(chunks, chunks[1:]):
        assert b.start < a.end  # windows overlap
    assert all(c.metadata["n_tokens"] <= 60 for c in chunks)
    assert chunks[0].enriched_text == chunks[0].text  # baseline has no enrichment


def test_fixed_rejects_bad_overlap():
    with pytest.raises(ValueError):
        FixedTokenChunker(size=10, overlap=10)


def test_layout_small_table_is_atomic(zorb):
    chunks = LayoutHybridChunker(SMALL).chunk_filing(zorb)
    tables = [c for c in chunks if c.element_type == ElementType.TABLE]
    assert len(tables) == 1
    t = tables[0]
    assert t.metadata["table_parts"] == 1
    assert "(in millions, except per share data)" in t.text and "Diluted earnings per share" in t.text
    footnote = [c for c in chunks if c.element_type == ElementType.FOOTNOTE]
    assert footnote and footnote[0].parent_id == t.parent_id  # footnote linked to its table


def test_layout_large_table_repeats_header():
    f = big_table_filing()
    chunks = LayoutHybridChunker(SMALL).chunk_filing(f)
    parts = [c for c in chunks if c.element_type == ElementType.TABLE]
    assert len(parts) > 1
    assert {c.metadata["table_parts"] for c in parts} == {len(parts)}
    for c in parts:
        lines = c.text.split("\n")
        assert lines[0] == "(in millions)"
        assert lines[1].startswith("|") and "2023" in lines[1]
        assert lines[2].startswith("| ---")
        assert c.metadata["n_tokens"] <= SMALL.table_max_tokens
    covered = [r for c in parts for r in range(c.metadata["row_range"][0], c.metadata["row_range"][1] + 1)]
    assert covered == list(range(30))  # every row exactly once, in order
    assert len({c.parent_id for c in parts}) == 1


def test_layout_prose_respects_section_boundaries_and_sizes(zorb):
    chunks = LayoutHybridChunker(SMALL).chunk_filing(zorb)
    prose = [c for c in chunks if c.element_type == ElementType.NARRATIVE]
    for c in prose:
        assert c.metadata["n_tokens"] <= SMALL.prose_max_tokens
        sec = next((s for s in zorb.sections if s.start <= c.start < s.end), None)
        if sec is not None:
            assert c.end <= sec.end  # no chunk straddles two Items
            assert c.section == sec.name


def test_enrichment_header(zorb):
    c = LayoutHybridChunker(SMALL, enrich=True).chunk_filing(zorb)[-2]
    header, _, body = c.enriched_text.partition("\n")
    assert header.startswith("[Ticker: ZORB | CIK: ") and "FY: 2023" in header
    assert f"Type: {c.element_type.value}]" in header
    assert body == c.text
    plain = LayoutHybridChunker(SMALL, enrich=False).chunk_filing(zorb)[-2]
    assert plain.enriched_text == plain.text


def test_layout_rejects_bad_sizes():
    with pytest.raises(ValueError):
        LayoutHybridChunker(LayoutChunkConfig(prose_min_tokens=100, prose_max_tokens=50))


def test_write_and_load_roundtrip(tmp_path, zorb):
    chunks = LayoutHybridChunker(SMALL).chunk_filing(zorb)
    manifest = write_chunks(tmp_path, chunks, {"strategy": "layout_hybrid"}, "abc")
    loaded, m2 = load_chunks(tmp_path)
    assert [c.chunk_id for c in loaded] == [c.chunk_id for c in chunks]
    assert m2["chunk_manifest_hash"] == manifest["chunk_manifest_hash"] == chunk_manifest_hash(loaded)
    assert m2["n_chunks"] == len(chunks)


def test_layout_overlap_starts_on_word_boundary(zorb):
    for c in LayoutHybridChunker(SMALL).chunk_filing(zorb):
        assert c.start == 0 or zorb.text[c.start - 1].isspace(), c.text[:20]


def test_hydrated_text_does_not_repeat_overlap(zorb):
    from finder_lab.indexing.store import ChunkStore

    chunks = LayoutHybridChunker(SMALL).chunk_filing(zorb)
    store = ChunkStore(chunks)
    pairs = [(i, i + 1) for i in range(len(chunks) - 1)
             if chunks[i].parent_id == chunks[i + 1].parent_id and chunks[i + 1].start < chunks[i].end]
    assert pairs  # the fixture produces overlapping prose windows
    for a, b in pairs:
        assert store.merged_text([a, b]) == zorb.text[chunks[a].start : chunks[b].end]
    enriched = store.merged_text([pairs[0][0], pairs[0][1]], "enriched_text")
    assert enriched.startswith("[Ticker: ZORB") and enriched.count("[Ticker:") == 1
