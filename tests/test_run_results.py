"""Per-run ``results/<run_id>.json`` / ``.md`` files and the ``report --backfill`` option.

The fixture is the ``summary.json`` of an offline smoke run (stand-in encoders, so
``reportable: false``) saved under the Stage 1 run ID
``20261230T135636Z_s1_layout_hybrid_b229e352``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from conftest import FIXTURES, run_cli
from finder_lab.evaluation.run_results import (
    backfill_results,
    run_markdown,
    write_run_results,
)
from finder_lab.utils.io import read_json, write_json

RUN_ID = "20261230T135636Z_s1_layout_hybrid_b229e352"
KS = (5, 10, 20, 50)


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    dest = tmp_path / "runs" / RUN_ID
    shutil.copytree(FIXTURES / "runs" / RUN_ID, dest)
    return dest


def _row(md: str, prefix: str) -> list[str]:
    line = next(ln for ln in md.splitlines() if ln.startswith(prefix))
    return [c.strip() for c in line.strip("|").split("|")]


def test_result_json_mirrors_summary(run_dir: Path, tmp_path: Path):
    summary = read_json(run_dir / "summary.json")
    printed = write_run_results(run_dir, tmp_path / "results")
    saved = read_json(tmp_path / "results" / f"{RUN_ID}.json")
    assert saved == printed
    assert list(saved) == ["run_id", "run_dir", "reportable", "non_reportable_reasons", "all",
                           "qualitative", "quantitative"]
    assert saved["run_id"] == RUN_ID and saved["run_dir"] == str(run_dir)
    assert saved["reportable"] is False
    assert saved["non_reportable_reasons"] == summary["non_reportable_reasons"]
    for name in ("all", "qualitative", "quantitative"):
        assert saved[name] == summary["slices"][name]["metrics"]
        assert {f"recall@{k}" for k in KS} <= saved[name].keys()


def test_markdown_keeps_summary_slice_table_and_adds_every_k(run_dir: Path, tmp_path: Path):
    summary = read_json(run_dir / "summary.json")
    write_run_results(run_dir, tmp_path / "results")
    md = (tmp_path / "results" / f"{RUN_ID}.md").read_text(encoding="utf-8")
    assert md.startswith(f"# Run {RUN_ID}\n")
    assert "- label: `s1_layout_hybrid`  split: `dev`  rung: `E3`" in md
    assert "chunking: `layout_hybrid`" in md
    assert "- reportable: **False** (dataset revision not pinned" in md
    assert "- metric schema: v2 (span_union)" in md and "- qrels: 12 queries with references" in md
    assert "| fallback % | cliff % | p95 ms |" in md

    for name in ("all", "qualitative", "quantitative"):
        s = summary["slices"][name]
        head = _row(md, f"| {name} | {s['n_queries']} |")
        assert head[2] == f"{s['metrics']['recall@10']:.4f}"
        assert head[-3:] == [f"{100 * s['fallback_rate']:.1f}",
                             f"{100 * s['recall_cliff_rate']:.1f}",
                             f"{s['latency_ms']['total']['p95']:.1f}"]
        for k in KS:
            cells = _row(md, f"| {name} | @{k} |")
            assert cells[2] == f"{s['metrics'][f'recall@{k}']:.4f}"
            assert cells[-1] == f"{s['metrics'][f'allev@{k}']:.4f}"

    # recall precision ndcg mrr map hit partialcov cov allev
    at50 = _row(md, "| all | @50 |")[2:]
    assert at50[1] == at50[2] == at50[3] == "—"  # precision@50, nDCG@50, MRR@50 are undefined
    assert _row(md, "| all | @10 |")[5] == f"{summary['slices']['all']['metrics']['mrr@10']:.4f}"
    assert md.rstrip().endswith("Failure tags: MAPPING_ERROR=3")


def test_absent_metric_renders_as_dash_not_zero(run_dir: Path):
    summary = read_json(run_dir / "summary.json")
    del summary["slices"]["quantitative"]["metrics"]["recall@10"]
    md = run_markdown(summary)
    assert _row(md, "| quantitative | 3 |")[2] == "—"
    assert _row(md, "| quantitative | @10 |")[2] == "—"


def test_backfill_writes_missing_json_keeps_existing_and_refreshes_md(
    run_dir: Path, tmp_path: Path
):
    runs, results = run_dir.parent, tmp_path / "results"
    kept = runs / "20261230T140000Z_s1_fixed_512_00000000"
    shutil.copytree(run_dir, kept)
    summary = read_json(kept / "summary.json")
    write_json(kept / "summary.json", {**summary, "run_id": kept.name, "label": "s1_fixed_512"})
    write_json(results / f"{kept.name}.json", {"hand": "kept"})
    (results / f"{kept.name}.md").write_text("stale\n", encoding="utf-8")
    (runs / "crashed").mkdir()
    write_json(runs / "broken" / "summary.json", {"phase": 1})

    before = sorted(p.name for p in results.iterdir())
    plan = backfill_results(runs, results, dry_run=True)
    assert sorted(p.name for p in results.iterdir()) == before
    assert plan["json_written"] == [RUN_ID] and plan["json_kept"] == [kept.name]

    assert run_cli("report", "--backfill", "--runs-dir", runs, "--results-dir", results) == 0
    report = json.loads(Path(results / f"{RUN_ID}.json").read_text(encoding="utf-8"))
    assert report["run_dir"] == str(run_dir)
    assert report["all"] == summary["slices"]["all"]["metrics"]
    assert read_json(results / f"{kept.name}.json") == {"hand": "kept"}
    refreshed = (results / f"{kept.name}.md").read_text(encoding="utf-8")
    assert refreshed.startswith(f"# Run {kept.name}") and "| all | @50 |" in refreshed

    out = backfill_results(runs, results)
    assert out["json_written"] == [] and sorted(out["json_kept"]) == sorted([RUN_ID, kept.name])
    assert sorted(out["md_written"]) == sorted([RUN_ID, kept.name])
    assert out["skipped"] == [{"run_dir": str(runs / "crashed"), "reason": "no summary.json"}]
    assert [f["run_dir"] for f in out["failed"]] == [str(runs / "broken")]

    only = backfill_results(runs, tmp_path / "subset", run_dirs=[run_dir])
    assert only["json_written"] == [RUN_ID] and only["md_written"] == [RUN_ID]


def test_report_requires_table_and_runs_unless_backfilling(capsys):
    for argv in (("report",), ("report", "--table", "ladder"),
                 ("report", "--backfill", "--table", "ladder")):
        with pytest.raises(SystemExit) as exc:
            run_cli(*argv)
        assert exc.value.code == 2
    assert "--backfill" in capsys.readouterr().err
