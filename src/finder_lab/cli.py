"""``finder-lab`` command line interface.

Commands: download, verify-data, inspect-data, prepare, split, chunk, index, tune, evaluate,
compare, report, serve. Every command takes ``--config`` (YAML, may ``extends:`` others), repeatable
``--override key.path=value`` and ``--dry-run`` (print the resolved plan, no side effects).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from finder_lab.config import ExperimentConfig, deep_merge, load_config, parse_override
from finder_lab.evaluation.metrics import MetricSchemaError
from finder_lab.evaluation.reporting import TABLE_CHOICES
from finder_lab.evaluation.splits import LeakageError
from finder_lab.indexing.store import IndexAlignmentError
from finder_lab.ingestion.provenance import ProvenanceError
from finder_lab.retrieval.factory import ConfigError
from finder_lab.utils.env import NetworkDisabledError
from finder_lab.utils.hashing import sha256_file
from finder_lab.utils.io import read_json, write_json

COMMANDS = (
    "download", "verify-data", "inspect-data", "prepare", "split", "chunk", "index", "tune",
    "evaluate", "compare", "report", "serve",
)


def _emit(obj: Any) -> None:
    print(json.dumps(obj, indent=2, default=str))


def load_cfg(args: argparse.Namespace) -> ExperimentConfig:
    overrides: dict[str, Any] = {}
    for expr in args.override or []:
        overrides = deep_merge(overrides, parse_override(expr))
    return load_config(args.config, overrides)


def chunk_set_name(cfg: ExperimentConfig) -> str:
    n = cfg.chunking.max_filings
    return cfg.chunking.strategy + (f"__first{n}" if n else "")


def chunk_dir(cfg: ExperimentConfig) -> Path:
    return cfg.paths.resolve("chunks_dir") / chunk_set_name(cfg)


def index_root(cfg: ExperimentConfig) -> Path:
    return cfg.paths.resolve("index_dir") / chunk_set_name(cfg) / str(cfg.index.name)


# --- commands -------------------------------------------------------------------------------
def cmd_download(cfg: ExperimentConfig, args: argparse.Namespace) -> Any:
    if args.dry_run:
        return {"plan": "download FinDER from Hugging Face and verify it",
                "repo": cfg.dataset.hf_repo,
                "revision": cfg.dataset.revision,
                "requires": "FINDER_ALLOW_NETWORK=1, HF_TOKEN with FinDER access"}
    from finder_lab.ingestion.download import download_finder

    return download_finder(cfg, allow_unpinned=args.allow_unpinned)


def cmd_verify(cfg: ExperimentConfig, args: argparse.Namespace) -> Any:
    from finder_lab.ingestion.prepare import processed_paths
    from finder_lab.ingestion.provenance import ProvenanceError, download_manifest_path

    qa = cfg.paths.resolve("raw_qa")
    if args.dry_run:
        return {"plan": "verify existing raw files against the pinned Hugging Face commit",
                "repo": cfg.dataset.hf_repo, "revision": cfg.dataset.revision,
                "writes": [str(download_manifest_path(qa)),
                           None if args.no_stamp else str(processed_paths(cfg)["manifest"])],
                "requires": "FINDER_ALLOW_NETWORK=1, HF_TOKEN with FinDER access"}
    from finder_lab.ingestion.download import verify_existing

    report = verify_existing(cfg, stamp_corpus=not args.no_stamp)
    if not report["verified"]:
        raise ProvenanceError("local data does not match the pinned revision: "
                              + "; ".join(report["problems"]))
    return report


def cmd_inspect(cfg: ExperimentConfig, args: argparse.Namespace) -> Any:
    from finder_lab.ingestion.archive import inspect_archive
    from finder_lab.ingestion.finder_dataset import load_finder_records, validate_records
    from finder_lab.ingestion.prepare import processed_paths
    from finder_lab.ingestion.provenance import (
        dataset_reasons,
        download_manifest_path,
        download_manifest_problems,
    )

    qa, zp = cfg.paths.resolve("raw_qa"), cfg.paths.resolve("raw_zip")
    if args.dry_run:
        return {"plan": "inspect", "raw_qa": str(qa), "raw_zip": str(zp)}
    out: dict[str, Any] = {"raw_qa": str(qa), "raw_zip": str(zp)}
    out["qa"] = validate_records(load_finder_records(qa)) if qa.exists() else "MISSING"
    out["archive"] = inspect_archive(zp, cfg.dataset) if zp.exists() else "MISSING"
    zip_sha = sha256_file(zp) if zp.exists() else None
    qa_sha = sha256_file(qa) if qa.exists() else None
    dm_path = download_manifest_path(qa)
    dm = read_json(dm_path) if dm_path.exists() else None
    dm_problems = download_manifest_problems(dm)
    if dm is not None and not dm_problems:
        if zip_sha != dm["archive_sha256"]:
            dm_problems.append("raw archive changed since it was verified")
        if qa_sha != dm["qa_sha256"]:
            dm_problems.append("raw QA file changed since it was verified")
    out["download_checks"] = {"verified_revision": None if dm_problems else dm["revision"],
                              "problems": dm_problems}
    manifest_path = processed_paths(cfg)["manifest"]
    manifest = read_json(manifest_path) if manifest_path.exists() else None
    if manifest is not None:
        out["manifest_checks"] = {
            "archive_sha256_ok": zip_sha == manifest["archive_sha256"],
            "qa_sha256_ok": qa_sha == manifest["qa_sha256"],
            "dataset_revision": manifest.get("dataset_revision"),
            "provenance_verified": (manifest.get("provenance") or {}).get("verified", False),
        }
    out["dataset_reportability"] = {"configured_revision": cfg.dataset.revision,
                                    "reasons": dataset_reasons(cfg.dataset, manifest)}
    return out


def cmd_prepare(cfg: ExperimentConfig, args: argparse.Namespace) -> Any:
    from finder_lab.ingestion.prepare import prepare, processed_paths

    if args.dry_run:
        return {"plan": "prepare", "outputs": {k: str(v) for k, v in processed_paths(cfg).items()}}
    return prepare(cfg, limit_filings=args.limit_filings)


def cmd_split(cfg: ExperimentConfig, args: argparse.Namespace) -> Any:
    from finder_lab.evaluation.splits import make_splits
    from finder_lab.ingestion.prepare import load_queries, processed_paths

    path = processed_paths(cfg)["splits"]
    if args.dry_run:
        return {"plan": "split", "seed": cfg.split.seed, "dev_fraction": cfg.split.dev_fraction,
                "output": str(path)}
    if path.exists() and not args.force:
        raise ConfigError(f"{path} exists; splits are immutable once created (use --force to rebuild)")
    splits = make_splits(load_queries(cfg), cfg.split.seed, cfg.split.dev_fraction)
    write_json(path, splits)
    return {k: (len(v) if isinstance(v, list) else v) for k, v in splits.items()}


def cmd_chunk(cfg: ExperimentConfig, args: argparse.Namespace) -> Any:
    from finder_lab.chunking.base import chunk_corpus, write_chunks
    from finder_lab.chunking.factory import get_chunker
    from finder_lab.ingestion.manifest import corpus_hash
    from finder_lab.ingestion.prepare import load_filings

    out_dir = chunk_dir(cfg)
    if args.dry_run:
        return {"plan": "chunk", "strategy": cfg.chunking.strategy, "output": str(out_dir)}
    filings = sorted(load_filings(cfg), key=lambda f: f.filing_id)
    if cfg.chunking.max_filings:
        filings = filings[: cfg.chunking.max_filings]
    chunks = chunk_corpus(get_chunker(cfg.chunking), filings)
    manifest = write_chunks(out_dir, chunks, cfg.chunking.model_dump(mode="json"), corpus_hash(filings))
    return {"output": str(out_dir), **{k: v for k, v in manifest.items() if k != "chunking_config"}}


def cmd_index(cfg: ExperimentConfig, args: argparse.Namespace) -> Any:
    from finder_lab.indexing.store import IndexBundle
    from finder_lab.retrieval.dense import build_encoder
    from finder_lab.retrieval.splade import build_sparse_encoder
    from finder_lab.utils.tokenization import get_tokenizer

    root = index_root(cfg)
    build = list(dict.fromkeys(
        [*cfg.index.build, *cfg.retrieval.components, *cfg.filter.fallback_components]
    ))
    missing_only = getattr(args, "missing_only", False)
    if args.dry_run:
        return {"plan": "index", "chunks": str(chunk_dir(cfg)), "output": str(root),
                "components": build, "missing_only": missing_only,
                "text_field": cfg.index.text_field,
                "dense": cfg.index.dense.model, "sparse": cfg.index.sparse.model}
    bundle = IndexBundle.create(root, chunk_dir(cfg), cfg.index.text_field)
    components = bundle.manifest["components"]
    built, reused = [], []

    def reuse_or_build(kind: str, key: str, files: list[Path]) -> bool:
        """Return True when a complete, registered component can be reused."""
        if not missing_only:
            return False
        entry = components.get(kind)
        registered = bool(entry) if kind == "bm25" else key in (entry or {})
        if registered:
            if not all(path.is_file() for path in files):
                raise IndexAlignmentError(
                    f"{root}: registered {kind} component is incomplete; "
                    "inspect it before rebuilding."
                )
            reused.append(kind)
            return True
        if any(path.exists() for path in files):
            raise IndexAlignmentError(
                f"{root}: unregistered {kind} files exist; inspect them before rebuilding."
            )
        return False

    if "bm25" in build:
        b = cfg.index.bm25
        bm25_files = [root / "bm25" / "bm25.json"]
        if missing_only and components.get("bm25"):
            if components["bm25"]["backend"] == "bm25s":
                bm25_files.append(root / "bm25" / "corpus_terms.json")
                bm25_dir = root / "bm25" / "bm25s"
                if not bm25_dir.is_dir() or not any(bm25_dir.iterdir()):
                    raise IndexAlignmentError(f"{root}: registered bm25 component is incomplete.")
            else:
                bm25_files.extend(root / "bm25" / name for name in (
                    "tf/postings.npz", "tf/vocab.json", "doc_len.npy"
                ))
        if not reuse_or_build("bm25", "", bm25_files):
            bundle.add_bm25(b.k1, b.b, b.remove_stopwords, b.backend)
            built.append("bm25")
    if "dense" in build:
        from finder_lab.indexing.store import slug

        encoder = build_encoder(cfg.index.dense)
        key = slug(encoder.name)
        if not reuse_or_build("dense", key, [root / "dense" / key / "vectors.npy"]):
            bundle.add_dense(encoder, cfg.index.vector_backend,
                             get_tokenizer(cfg.chunking.tokenizer))
            built.append("dense")
    if "sparse" in build:
        from finder_lab.indexing.store import slug

        encoder = build_sparse_encoder(cfg.index.sparse)
        key = slug(encoder.name)
        files = [root / "sparse" / key / name for name in ("postings.npz", "vocab.json")]
        if not reuse_or_build("sparse", key, files):
            bundle.add_sparse(encoder)
            built.append("sparse")
    return {"output": str(root), "manifest": bundle.manifest, "built": built, "reused": reused}


def _eval_inputs(cfg: ExperimentConfig, split: str, purpose: str = "evaluation"):
    from finder_lab.evaluation.qrels import build_qrels
    from finder_lab.evaluation.runner import select_queries
    from finder_lab.indexing.store import IndexBundle
    from finder_lab.ingestion.prepare import (
        load_filing_texts,
        load_gold,
        load_queries,
        processed_paths,
    )

    splits_path = processed_paths(cfg)["splits"]
    if not splits_path.exists():
        raise FileNotFoundError(f"{splits_path} missing: run `finder-lab split` first")
    splits = read_json(splits_path)
    queries = select_queries(cfg, load_queries(cfg), splits, split, purpose)
    bundle = IndexBundle.load(index_root(cfg))
    query_ids = [q.query_id for q in queries]
    wanted = set(query_ids)
    gold = load_gold(cfg)
    texts = load_filing_texts(cfg, {g.filing_id for g in gold
                                    if g.query_id in wanted and g.filing_id})
    qrels = build_qrels(gold, bundle.store.chunks, cfg.evaluation.qrels, query_ids,
                        filing_texts=texts)
    return bundle, queries, qrels, splits["split_hash"]


def cmd_tune(cfg: ExperimentConfig, args: argparse.Namespace) -> Any:
    from finder_lab.evaluation.runner import make_run_id
    from finder_lab.evaluation.tuning import tune_e5

    split = args.split or "dev"
    if args.dry_run:
        return {"plan": "tune E5 (k1, b, alpha)", "split": split,
                "grid": (cfg.retrieval.tuning.model_dump() if cfg.retrieval.tuning else "default")}
    bundle, queries, qrels, _ = _eval_inputs(cfg, split, purpose="tuning")
    result = tune_e5(cfg, bundle, queries, qrels, split)
    out = cfg.paths.resolve("runs_dir") / (make_run_id(cfg) + "_tuning") / "tuning.json"
    write_json(out, result)
    return {"output": str(out), "best": result["best"], "overrides": result["overrides"]}


def build_service(cfg: ExperimentConfig, bundle=None, cache_dir: str | Path | None = None):
    """``cache_dir`` (evaluation only, with ``generation.cache``) caches generation calls; the API
    serves uncached."""
    from finder_lab.generation.generator import GroundedGenerator
    from finder_lab.generation.service import QueryService
    from finder_lab.indexing.store import IndexBundle
    from finder_lab.llm import CachedLLMClient, build_llm_client
    from finder_lab.pipelines.workflow import BoundedWorkflow
    from finder_lab.retrieval.factory import build_pipeline
    from finder_lab.utils.tokenization import get_tokenizer

    bundle = bundle or IndexBundle.load(index_root(cfg))
    pipeline = build_pipeline(cfg, bundle)
    g = cfg.generation
    llm = build_llm_client(g.llm.provider, g.llm.model, g.llm.temperature, g.llm.max_output_tokens)
    if cache_dir is not None and g.cache:
        llm = CachedLLMClient(llm, cache_dir, "generation", {
            "provider": g.llm.provider, "model": g.llm.model, "temperature": g.llm.temperature,
            "max_output_tokens": g.llm.max_output_tokens,
            "corpus_hash": bundle.manifest.get("corpus_hash")})
    generator = GroundedGenerator(llm, g, bundle.store, get_tokenizer(cfg.chunking.tokenizer))
    workflow = None
    if g.workflow == "bounded":
        reformulator = llm if g.llm.provider == "gemini" else None
        workflow = BoundedWorkflow(pipeline, generator, reformulator, g.max_reformulations,
                                   g.min_term_coverage)
    return QueryService(pipeline, generator, workflow)


def llm_call_budget(cfg: ExperimentConfig, phase: int) -> dict[str, Any]:
    """Maximum LLM requests per evaluated query (before cache hits)."""
    filt = 0
    if cfg.filter.mode.value == "llm_primary":
        filt = 1 + (1 if cfg.filter.llm.step_up_model else 0)
    if phase == 1:
        return {"filter": filt, "generation": 0, "judge": 0}
    g = cfg.generation
    reform = g.max_reformulations if g.workflow == "bounded" and g.llm.provider == "gemini" else 0
    return {"filter": filt, "generation": 1 + min(reform, 2),
            "judge": 1 if g.judge.enabled else 0, "supporting_metrics": 0}


def cmd_evaluate(cfg: ExperimentConfig, args: argparse.Namespace) -> Any:
    phase = args.phase or cfg.phase
    rescore = getattr(args, "rescore", None)
    if rescore:
        phase = 2
    split = args.split or cfg.evaluation.split
    if args.dry_run:
        from finder_lab.evaluation.splits import guard_split

        guard_split(split, frozen=cfg.frozen, purpose="evaluation")
        plan = {"plan": f"evaluate phase {phase}", "split": split, "index": str(index_root(cfg)),
                "rung": cfg.retrieval.rung, "filter_mode": cfg.filter.mode.value,
                "config_hash": cfg.config_hash(),
                "max_queries": cfg.evaluation.max_queries,
                "llm_calls_per_query_max": llm_call_budget(cfg, phase)}
        if phase == 2:
            plan.update({"generation_model": cfg.generation.llm.model,
                         "workflow": cfg.generation.workflow,
                         "judge": cfg.generation.judge.model_dump(mode="json"),
                         "rescore": rescore})
        return plan
    if rescore:
        from finder_lab.evaluation.run_results import run_result
        from finder_lab.generation.answer_eval import rescore_run
        from finder_lab.generation.judge import build_judge

        judge = build_judge(cfg.generation.judge, cfg.paths.resolve("cache_dir"))
        return run_result(rescore_run(cfg, rescore, judge))
    from finder_lab.evaluation.run_results import run_result

    bundle, queries, qrels, split_hash = _eval_inputs(cfg, split)
    if phase == 1:
        from finder_lab.evaluation.runner import evaluate_retrieval
        from finder_lab.retrieval.factory import build_pipeline

        summary = evaluate_retrieval(cfg, build_pipeline(cfg, bundle), bundle, queries, qrels,
                                     split, split_hash)
        return run_result(summary)
    from finder_lab.generation.answer_eval import evaluate_generation
    from finder_lab.generation.judge import build_judge
    from finder_lab.ingestion.prepare import load_answers

    cache_dir = cfg.paths.resolve("cache_dir")
    judge = build_judge(cfg.generation.judge, cache_dir)
    summary = evaluate_generation(cfg, build_service(cfg, bundle, cache_dir), bundle, queries,
                                  load_answers(cfg), qrels, split, split_hash, judge=judge)
    return run_result(summary)


def cmd_compare(args: argparse.Namespace) -> Any:
    from finder_lab.evaluation.failure_analysis import diff_runs
    from finder_lab.evaluation.reporting import check_metric_schemas
    from finder_lab.evaluation.significance import compare_runs
    from finder_lab.utils.io import read_jsonl

    a_dir, b_dir = Path(args.a), Path(args.b)
    if args.dry_run:
        return {"plan": "compare", "a": str(a_dir), "b": str(b_dir), "metrics": args.metrics}
    rows_a, rows_b = read_jsonl(a_dir / "per_query.jsonl"), read_jsonl(b_dir / "per_query.jsonl")
    sa, sb = read_json(a_dir / "summary.json"), read_json(b_dir / "summary.json")
    legacy = check_metric_schemas([sa, sb], args.allow_metric_schema_mismatch)
    warning = (f"metric schema mismatch ({', '.join(legacy)}): Cov/AllEv semantics differ; "
               "deltas on coverage metrics are not meaningful") if legacy else None
    result = {
        "a": sa["run_id"], "b": sb["run_id"],
        "reportable": bool(sa.get("reportable") and sb.get("reportable")) and not legacy,
        "metric_schema_warning": warning,
        "significance": {
            s: compare_runs(rows_a, rows_b, args.metrics, args.permutations, s)
            for s in ("all", "qualitative", "quantitative")
        },
        "diff": diff_runs(rows_a, rows_b),
    }
    write_json(b_dir / f"compare_vs_{sa['run_id']}.json", result)
    lines = [f"# {sb['label']} vs {sa['label']} (B - A)", "",
             f"reportable: **{result['reportable']}**", ""]
    if warning:
        lines += [f"> WARNING: {warning}", ""]
    lines += ["| slice | metric | n | A | B | delta | p | 95% CI |",
              "|---|---|---|---|---|---|---|---|"]
    for s, block in result["significance"].items():
        for m, v in block["metrics"].items():
            if v["mean_a"] is None:
                continue
            lines.append(f"| {s} | {m} | {v['n_paired']} | {v['mean_a']:.4f} | "
                         f"{v['mean_b']:.4f} | {v['delta']:+.4f} | {v['p_value']:.4f} | "
                         f"[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] |")
    d = result["diff"]
    lines += ["", f"fixed: {len(d['fixed'])}, regressed: {len(d['regressed'])}, "
              f"persistent misses: {len(d['persistent_misses'])} (metric {d['metric']})"]
    out_md = Path(args.results_dir) / f"compare_{sb['run_id']}_vs_{sa['run_id']}.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"output": str(out_md), "n_paired": result["significance"]["all"]["n_paired"],
            "fixed": len(d["fixed"]), "regressed": len(d["regressed"])}


def cmd_report(args: argparse.Namespace) -> Any:
    from finder_lab.evaluation.reporting import check_metric_schemas, load_summaries, render_table

    if args.backfill:
        from finder_lab.evaluation.run_results import backfill_results

        return backfill_results(args.runs_dir, args.results_dir, args.runs, dry_run=args.dry_run)
    if args.dry_run:
        return {"plan": "report", "table": args.table, "runs": args.runs}
    summaries = load_summaries(args.runs)
    check_metric_schemas(summaries, args.allow_metric_schema_mismatch)
    md = render_table(args.table, summaries, args.slice)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(md, encoding="utf-8")
    return md


def cmd_serve(cfg: ExperimentConfig, args: argparse.Namespace) -> Any:
    if args.dry_run:
        return {"plan": "serve", "host": args.host, "port": args.port, "index": str(index_root(cfg)),
                "llm": cfg.generation.llm.model, "workflow": cfg.generation.workflow}
    import uvicorn

    from finder_lab.api.app import configure_json_logging, create_app

    configure_json_logging()
    uvicorn.run(create_app(build_service(cfg)), host=args.host, port=args.port, log_config=None)
    return None


# --- parser ---------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="finder-lab", description="FinDER retrieval & RAG lab")
    sub = p.add_subparsers(dest="command", required=True)

    def add(name: str, needs_config: bool = True, **kw: Any) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, **kw)
        if needs_config:
            sp.add_argument("--config", required=True, help="YAML experiment config")
            sp.add_argument("--override", "-o", action="append", metavar="KEY=VALUE",
                            help="override a config value, e.g. retrieval.fusion.rrf_k=30")
        sp.add_argument("--dry-run", action="store_true", help="print the plan; no side effects")
        return sp

    d = add("download", help="download FinDER (network-gated)")
    d.add_argument("--allow-unpinned", action="store_true",
                   help="download the default branch (runs stay non-reportable until pinned)")
    v = add("verify-data", help="verify existing raw files against the pinned commit (network)")
    v.add_argument("--no-stamp", action="store_true",
                   help="only write the verified download manifest; leave corpus_manifest.json")
    add("inspect-data", help="validate raw QA, archive, checksums and dataset provenance")
    pr = add("prepare", help="parse filings, map evidence spans")
    pr.add_argument("--limit-filings", type=int)
    s = add("split", help="reproducible dev/test split")
    s.add_argument("--force", action="store_true")
    add("chunk", help="chunk the prepared corpus (Stage 1 strategies)")
    ix = add("index", help="build aligned BM25 / dense / sparse indexes")
    ix.add_argument("--missing-only", action="store_true",
                    help="reuse registered components and build only missing ones")
    t = add("tune", help="E5 dev-only grid over k1, b, alpha")
    t.add_argument("--split", choices=["dev", "test"])
    e = add("evaluate", help="phase 1 retrieval or phase 2 generation evaluation")
    e.add_argument("--phase", type=int, choices=[1, 2])
    e.add_argument("--split", choices=["dev", "test"])
    e.add_argument("--rescore", metavar="RUN_DIR",
                   help="phase 2: re-judge a saved run's generations (no regeneration)")
    c = add("compare", needs_config=False, help="paired significance + run diffs")
    c.add_argument("--a", required=True, help="baseline run dir (e.g. E3)")
    c.add_argument("--b", required=True, help="candidate run dir")
    c.add_argument("--metrics", nargs="+",
                   default=["recall@10", "ndcg@10", "mrr@10", "hit@10", "partialcov@10",
                            "cov@10", "allev@10"])
    c.add_argument("--permutations", type=int, default=10000)
    c.add_argument("--results-dir", default="results")
    c.add_argument("--allow-metric-schema-mismatch", action="store_true",
                   help="compare runs from different metric schemas (marked non-reportable)")
    r = add("report", needs_config=False,
            help="render Tables 1-3, the Stage 1 chunking or the Stage 6 generation tables, "
                 "or --backfill per-run results/<run_id>.json and .md files")
    r.add_argument("--table", choices=list(TABLE_CHOICES))
    r.add_argument("--runs", nargs="+",
                   help="run dirs to tabulate (with --backfill: only these runs)")
    r.add_argument("--slice", default="all", choices=["all", "qualitative", "quantitative"])
    r.add_argument("--out")
    r.add_argument("--allow-metric-schema-mismatch", action="store_true",
                   help="render legacy-schema runs; their coverage cells are marked")
    r.add_argument("--backfill", action="store_true",
                   help="write missing results/<run_id>.json and regenerate results/<run_id>.md "
                        "from every run's summary.json")
    r.add_argument("--runs-dir", default="artifacts/runs", help="--backfill: run directories")
    r.add_argument("--results-dir", default="results", help="--backfill: output directory")
    sv = add("serve", help="run the FastAPI POST /query service")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    return p


HANDLERS = {
    "download": cmd_download, "verify-data": cmd_verify, "inspect-data": cmd_inspect,
    "prepare": cmd_prepare,
    "split": cmd_split, "chunk": cmd_chunk, "index": cmd_index, "tune": cmd_tune,
    "evaluate": cmd_evaluate, "serve": cmd_serve,
}


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "report":
        if args.backfill and args.table:
            parser.error("report: --backfill does not take --table")
        if not args.backfill and not (args.table and args.runs):
            parser.error("report: --table and --runs are required (or use --backfill)")
    try:
        if args.command == "compare":
            out = cmd_compare(args)
        elif args.command == "report":
            out = cmd_report(args)
        else:
            out = HANDLERS[args.command](load_cfg(args), args)
    except (LeakageError, NetworkDisabledError, IndexAlignmentError, ConfigError,
            MetricSchemaError, ProvenanceError, FileNotFoundError) as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    if isinstance(out, str):
        print(out)
    elif out is not None:
        _emit(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
