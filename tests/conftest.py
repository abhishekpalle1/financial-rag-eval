"""Shared offline fixtures: a synthetic FinDER-like corpus built into a temporary directory.

Nothing here touches the network or the real ``data/`` tree; the smoke config swaps every heavy
backend for a deterministic stand-in (hashing dense, lexical-TF sparse, offline extractive LLM).
"""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import pytest

from finder_lab.cli import main
from finder_lab.config import ExperimentConfig, load_config

REPO = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures"
SMOKE_CONFIG = REPO / "configs" / "smoke" / "fixture.yaml"


def build_raw(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(raw_dir / "10-k.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted((FIXTURES / "filings").iterdir()):
            zf.write(f, arcname=f"10-K/{f.name}")
    shutil.copy(FIXTURES / "finder_qa.jsonl", raw_dir / "finder_qa.jsonl")
    shutil.copy(FIXTURES / "company_tickers.json", raw_dir / "company_tickers.json")


def write_config(root: Path, name: str = "config.yaml", extends: Path = SMOKE_CONFIG,
                 extra: str = "") -> Path:
    text = (
        f"extends: {extends.as_posix()}\n"
        "paths:\n"
        f"  root: {root.as_posix()}\n"
        "  raw_qa: raw/finder_qa.jsonl\n"
        "  raw_zip: raw/10-k.zip\n"
        "  company_tickers: raw/company_tickers.json\n"
        "  processed_dir: processed\n"
        "  chunks_dir: chunks\n"
        "  index_dir: indexes\n"
        "  runs_dir: runs\n"
        "  results_dir: results\n"
        f"  ticker_aliases: {(REPO / 'configs' / 'resources' / 'ticker_aliases.yaml').as_posix()}\n"
        + extra
    )
    path = root / name
    path.write_text(text, encoding="utf-8")
    return path


def run_cli(*argv: str) -> int:
    return main([str(a) for a in argv])


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    build_raw(tmp_path / "raw")
    return tmp_path


@pytest.fixture
def smoke_cfg_path(workspace: Path) -> Path:
    return write_config(workspace)


@pytest.fixture(scope="session")
def built(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """prepare -> split -> chunk -> index once per session; tests must treat it as read-only."""
    root = tmp_path_factory.mktemp("built")
    build_raw(root / "raw")
    cfg_path = write_config(root)
    for cmd in ("prepare", "split", "chunk", "index"):
        assert run_cli(cmd, "--config", cfg_path) == 0, cmd
    cfg: ExperimentConfig = load_config(cfg_path)
    return {"root": root, "config_path": cfg_path, "cfg": cfg}
