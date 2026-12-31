"""Stage 2 inheritance and incremental indexing on the offline fixture."""

from __future__ import annotations

import json
from pathlib import Path

from conftest import run_cli
from finder_lab.config import load_config


def test_stage2_uses_fixed_enriched():
    fixed = load_config("configs/chunking/fixed_512.yaml")
    for path in sorted(Path("configs/retrieval").glob("e[1-7]_*.yaml")):
        cfg = load_config(path)
        assert cfg.chunking == fixed.chunking
        assert cfg.index.name == fixed.index.name
        assert cfg.index.text_field == "enriched_text"
        assert cfg.paths.chunks_dir == fixed.paths.chunks_dir
    assert fixed.chunking.strategy == "fixed" and fixed.chunking.enrich_header


def test_missing_only_preserves_existing_components(workspace, smoke_cfg_path, capsys):
    cfg = ["--config", smoke_cfg_path]
    for command in ("prepare", "chunk"):
        assert run_cli(command, *cfg) == 0
        capsys.readouterr()
    assert run_cli("index", *cfg, "-o", "index.build=[bm25,dense]") == 0
    first = json.loads(capsys.readouterr().out)
    root = Path(first["output"])
    dense = next((root / "dense").rglob("vectors.npy"))
    bm25 = root / "bm25" / "bm25.json"
    times = [p.stat().st_mtime_ns for p in (dense, bm25)]
    assert run_cli("index", *cfg, "--missing-only") == 0
    second = json.loads(capsys.readouterr().out)
    assert second["built"] == ["sparse"]
    assert second["reused"] == ["bm25", "dense"]
    assert times == [p.stat().st_mtime_ns for p in (dense, bm25)]
    assert run_cli("index", *cfg, "--missing-only") == 0
    third = json.loads(capsys.readouterr().out)
    assert third["built"] == []
    assert third["reused"] == ["bm25", "dense", "sparse"]

    dense.unlink()
    assert run_cli("index", *cfg, "--missing-only") == 2
    assert "incomplete" in capsys.readouterr().err
