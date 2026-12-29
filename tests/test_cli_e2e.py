"""End-to-end CLI flow on the synthetic corpus, plus the leakage / immutability / dry-run guards."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from conftest import run_cli
from finder_lab.config import load_config
from finder_lab.evaluation.runner import non_reportable_reasons
from finder_lab.utils.io import read_json, read_jsonl, write_json


def _out(capsys) -> dict:
    return json.loads(capsys.readouterr().out)


def _files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file())


def test_full_flow(workspace: Path, smoke_cfg_path: Path, capsys):
    cfg = ["--config", smoke_cfg_path]
    assert run_cli("inspect-data", *cfg) == 0
    assert _out(capsys)["qa"]["n_records"] == 16

    for cmd in ("prepare", "split", "chunk", "index"):
        assert run_cli(cmd, *cfg) == 0, cmd
        capsys.readouterr()
    assert run_cli("split", *cfg) == 2  # immutable without --force
    assert "immutable" in capsys.readouterr().err

    assert run_cli("inspect-data", *cfg) == 0
    checks = _out(capsys)["manifest_checks"]
    assert checks["archive_sha256_ok"] and checks["qa_sha256_ok"]

    assert run_cli("evaluate", *cfg, "--phase", "1", "--split", "dev") == 0
    e3 = _out(capsys)
    assert e3["reportable"] is False and 0.0 <= e3["all"]["recall@10"] <= 1.0
    e3_dir = Path(e3["run_dir"])
    summary = read_json(e3_dir / "summary.json")
    assert summary["reportable"] is False and summary["split"] == "dev"
    rows = read_jsonl(e3_dir / "per_query.jsonl")
    assert rows and all(r["query_id"] for r in rows)
    assert summary["metric_schema"]["version"] == 2
    refs = summary["qrels"]["references"]
    assert refs["n_references"] >= len(rows) and refs["coverage_basis"].get("alnum", 0) > 0
    assert refs["n_mapped"] + refs["n_unmapped"] == refs["n_references"]
    for r in rows:
        assert len(r["reference_coverage"]) >= 1
        for k in (5, 10, 20, 50):
            p, c = r["metrics"][f"partialcov@{k}"], r["metrics"][f"cov@{k}"]
            assert 0.0 <= c <= p <= 1.0 and r["metrics"][f"allev@{k}"] in (0.0, 1.0)

    assert run_cli("evaluate", *cfg, "-o", "retrieval.rung=E1", "-o", "retrieval.components=[bm25]",
                   "--split", "dev") == 0
    e1 = _out(capsys)
    e1_dir = Path(e1["run_dir"])
    assert e1_dir != e3_dir
    # BM25-only uses no stand-in model, but the synthetic corpus is still not a pinned FinDER revision
    assert e1["reportable"] is False
    assert any("revision" in r for r in read_json(e1_dir / "summary.json")["non_reportable_reasons"])

    res_dir = workspace / "results"
    assert run_cli("compare", "--a", e1_dir, "--b", e3_dir, "--permutations", "200",
                   "--results-dir", res_dir) == 0
    cmp_out = _out(capsys)
    assert cmp_out["n_paired"] == len(rows)
    md = Path(cmp_out["output"]).read_text(encoding="utf-8")
    assert "reportable: **False**" in md

    table = res_dir / "ladder.md"
    assert run_cli("report", "--table", "ladder", "--runs", e1_dir, e3_dir, "--out", table) == 0
    capsys.readouterr()
    text = table.read_text(encoding="utf-8")
    assert "| E1 smoke_fixture †" in text and "| E3 smoke_fixture †" in text

    assert run_cli("report", "--table", "chunking", "--runs", e1_dir, e3_dir) == 0
    stage1 = capsys.readouterr().out
    assert "Stage 1A" in stage1 and "Stage 1B" in stage1 and "| Δ " in stage1

    # a summary without metric_schema is a v1 (reference-hit Cov/AllEv) run
    legacy_dir = workspace / "legacy_run"
    shutil.copytree(e1_dir, legacy_dir)
    legacy = read_json(legacy_dir / "summary.json")
    del legacy["metric_schema"]
    write_json(legacy_dir / "summary.json", legacy)
    legacy_cmp = ("compare", "--a", legacy_dir, "--b", e3_dir, "--permutations", "50",
                  "--results-dir", res_dir)
    assert run_cli(*legacy_cmp) == 2
    assert "MetricSchemaError" in capsys.readouterr().err
    assert run_cli("report", "--table", "ladder", "--runs", legacy_dir, e3_dir) == 2
    assert "MetricSchemaError" in capsys.readouterr().err
    assert run_cli(*legacy_cmp, "--allow-metric-schema-mismatch") == 0
    md = Path(_out(capsys)["output"]).read_text(encoding="utf-8")
    assert "WARNING: metric schema mismatch" in md and "reportable: **False**" in md
    assert run_cli("report", "--table", "ladder", "--runs", legacy_dir, e3_dir,
                   "--allow-metric-schema-mismatch") == 0
    assert "‡" in capsys.readouterr().out

    assert run_cli("evaluate", *cfg, "--phase", "2", "--split", "dev") == 0
    gen = _out(capsys)
    assert gen["reportable"] is False and 0.0 <= gen["abstention_rate"] <= 1.0

    assert run_cli("tune", *cfg) == 0
    tuned = _out(capsys)
    ov = tuned["overrides"]
    assert Path(tuned["output"]).exists()
    assert {"index.bm25.k1", "index.bm25.b", "retrieval.fusion.weights"} <= ov.keys()
    assert sum(ov["retrieval.fusion.weights"]) == 1.0  # [alpha, 1 - alpha]


def test_test_split_requires_frozen(built, capsys):
    cfg = ["--config", built["config_path"]]
    assert run_cli("evaluate", *cfg, "--split", "test") == 2
    assert "LeakageError" in capsys.readouterr().err
    assert run_cli("evaluate", *cfg, "--split", "test", "--dry-run") == 2
    assert run_cli("tune", *cfg, "--split", "test") == 2


def test_dry_run_has_no_side_effects(workspace: Path, smoke_cfg_path: Path, capsys):
    before = _files(workspace)
    for cmd in ("prepare", "split", "chunk", "index", "tune", "serve", "download"):
        assert run_cli(cmd, "--config", smoke_cfg_path, "--dry-run") == 0, cmd
        assert "plan" in _out(capsys)
    assert _files(workspace) == before


def test_missing_inputs_fail_cleanly(workspace: Path, smoke_cfg_path: Path, capsys):
    assert run_cli("chunk", "--config", smoke_cfg_path) == 2
    assert "FileNotFoundError" in capsys.readouterr().err


def test_reportability_requires_pinned_matching_corpus(smoke_cfg_path: Path):
    clean = {"retrieval": {"components": ["bm25"]}}
    assert non_reportable_reasons(load_config(smoke_cfg_path, clean)) == [
        "dataset revision not pinned (corpus provenance unverified)"]
    pinned = load_config(smoke_cfg_path, {**clean, "dataset": {"revision": "abc123"}})
    assert non_reportable_reasons(pinned) == []
    assert non_reportable_reasons(pinned, {"dataset_revision": "abc123"}) == []
    assert "prepared from revision None" in non_reportable_reasons(pinned, {"dataset_revision": None})[0]