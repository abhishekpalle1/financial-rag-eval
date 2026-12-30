"""Dataset provenance: tie local FinDER files to one Hugging Face commit, then to the corpus.

Every link is checked by hash, never by trusting a config value:

1. ``dataset.revision`` pins a 40-character commit SHA of ``Linq-AI-Research/FinDER``.
2. ``download`` or ``verify-data`` writes ``download_manifest.json`` next to the raw QA file only
   when, for that commit, the local ``10-k.zip`` has the upstream SHA-256 (Hugging Face LFS
   metadata) and the local QA records have the same canonical content hash as the upstream split.
3. ``prepare`` copies that record into ``corpus_manifest.json`` (``dataset_revision`` and
   ``provenance``) only if the files it parsed are byte-identical to the verified ones; otherwise
   ``dataset_revision`` stays ``null``.
4. ``evaluate`` (``runner.non_reportable_reasons``) requires the pinned SHA, the corpus manifest's
   revision and a consistent verified provenance block to agree.

This module is offline; the Hugging Face calls live in ``ingestion/download.py``.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from finder_lab.config import DatasetConfig, ExperimentConfig
from finder_lab.utils.hashing import sha256_file
from finder_lab.utils.io import read_json, write_json

PROVENANCE_SCHEMA_VERSION = 2
COMMIT_SHA = re.compile(r"[0-9a-f]{40}")
UNPINNED_REASON = "dataset revision not pinned (corpus provenance unverified)"
_HASH_FIELDS = ("archive_sha256", "archive_upstream_sha256", "qa_sha256", "qa_records_sha256")
PROVENANCE_KEYS = (
    "hf_repo", "revision", "split", "method", "verified_at", "archive_filename",
    "archive_sha256", "archive_upstream_sha256", "archive_upstream_sha256_source",
    "qa_sha256", "qa_records_sha256", "n_records",
)


class ProvenanceError(ValueError):
    """Local data could not be tied to the pinned dataset revision."""


def is_commit_sha(revision: str | None) -> bool:
    return revision is not None and COMMIT_SHA.fullmatch(revision) is not None


def records_sha256(records: Iterable[Mapping[str, Any]]) -> str:
    """SHA-256 of QA records as canonical JSON lines, sorted, so it is independent of record order
    and of how the export was formatted (only the content counts)."""
    lines = sorted(
        json.dumps(dict(r), sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
        for r in records
    )
    h = hashlib.sha256()
    for line in lines:
        h.update(line.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def download_manifest_path(raw_qa: str | Path) -> Path:
    return Path(raw_qa).parent / "download_manifest.json"


@dataclass(frozen=True)
class UpstreamSnapshot:
    """What the Hugging Face Hub reports for one commit (built by ``download.fetch_upstream``)."""

    hf_repo: str
    revision: str  # resolved commit SHA
    split: str
    archive_filename: str
    archive_sha256: str
    archive_sha256_source: str  # "lfs_metadata" or "hub_download"
    qa_records_sha256: str
    n_records: int


def verified_download_manifest(
    upstream: UpstreamSnapshot,
    qa_sha256: str,
    archive_sha256: str,
    method: str,
    requested_revision: str | None,
    library_versions: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    return {
        "provenance_schema": PROVENANCE_SCHEMA_VERSION,
        "verified": True,
        "method": method,
        "verified_at": datetime.now(UTC).isoformat(),
        "hf_repo": upstream.hf_repo,
        "requested_revision": requested_revision,
        "revision": upstream.revision,
        "split": upstream.split,
        "n_records": upstream.n_records,
        "archive_filename": upstream.archive_filename,
        "archive_sha256": archive_sha256,
        "archive_upstream_sha256": upstream.archive_sha256,
        "archive_upstream_sha256_source": upstream.archive_sha256_source,
        "qa_sha256": qa_sha256,
        "qa_records_sha256": upstream.qa_records_sha256,
        "library_versions": dict(library_versions or {}),
    }


def download_manifest_problems(dm: Mapping[str, Any] | None) -> list[str]:
    """Why a download manifest is not a verified record of one commit (empty = verified)."""
    if dm is None:
        return ["no download manifest (run `download` or `verify-data`)"]
    if dm.get("provenance_schema") != PROVENANCE_SCHEMA_VERSION or dm.get("verified") is not True:
        return ["download manifest is not verified "
                "(legacy or unpinned download; run `verify-data`)"]
    problems = []
    if not is_commit_sha(dm.get("revision")):
        problems.append(f"download manifest revision {dm.get('revision')!r} is not a commit SHA")
    missing = [f for f in _HASH_FIELDS if not dm.get(f)]
    if missing:
        problems.append("download manifest lacks " + ", ".join(missing))
    elif dm["archive_sha256"] != dm["archive_upstream_sha256"]:
        problems.append(f"local {dm.get('archive_filename', 'archive')} SHA-256 differs from the "
                        "upstream SHA-256 of the pinned revision")
    return problems


def corpus_provenance(
    dm: Mapping[str, Any] | None, archive_sha256: str | None, qa_sha256: str | None
) -> dict[str, Any]:
    """Provenance block for ``corpus_manifest.json``: verified only if the files ``prepare`` parsed
    are byte-identical to the ones the download manifest verified."""
    problems = download_manifest_problems(dm)
    if not problems:
        assert dm is not None
        for label, local, key in (("archive", archive_sha256, "archive_sha256"),
                                  ("QA file", qa_sha256, "qa_sha256")):
            if local != dm[key]:
                problems.append(f"{label} parsed by prepare differs from the verified download "
                                "(SHA-256)")
    if problems:
        return {"verified": False, "problems": problems}
    assert dm is not None
    return {"verified": True, **{k: dm.get(k) for k in PROVENANCE_KEYS}}


def stamp_corpus_manifest(manifest: Mapping[str, Any], dm: Mapping[str, Any]) -> dict[str, Any]:
    """Record verified provenance on an already prepared corpus, only when its recorded file hashes
    equal the verified download's; never assigns a revision on any other basis."""
    prov = corpus_provenance(dm, manifest.get("archive_sha256"), manifest.get("qa_sha256"))
    if not prov["verified"]:
        raise ProvenanceError("; ".join(prov["problems"]))
    return {**manifest, "dataset_revision": prov["revision"], "provenance": prov}


def corpus_problems(dataset: DatasetConfig, manifest: Mapping[str, Any] | None) -> list[str]:
    """Why the prepared corpus cannot be tied to the pinned ``dataset.revision``."""
    revision = dataset.revision
    if manifest is None:
        return ["no corpus manifest (run `prepare`); corpus provenance unverified"]
    if manifest.get("dataset_revision") != revision:
        return [f"corpus was prepared from revision {manifest.get('dataset_revision')!r}, "
                f"config pins {revision!r}"]
    prov = manifest.get("provenance") or {}
    if prov.get("verified") is not True:
        detail = "; ".join(prov.get("problems") or []) or "no provenance record"
        return [f"corpus provenance unverified ({detail})"]
    problems = []
    for key, want in (("revision", revision), ("hf_repo", dataset.hf_repo),
                      ("split", dataset.split)):
        if prov.get(key) != want:
            problems.append(f"corpus provenance {key} {prov.get(key)!r} != config {want!r}")
    if not (manifest.get("archive_sha256") == prov.get("archive_sha256")
            == prov.get("archive_upstream_sha256")):
        problems.append("corpus archive SHA-256 does not match the verified upstream archive")
    if manifest.get("qa_sha256") != prov.get("qa_sha256"):
        problems.append("corpus QA SHA-256 does not match the verified QA file")
    return problems


def dataset_reasons(dataset: DatasetConfig, manifest: Mapping[str, Any] | None) -> list[str]:
    """Non-reportable dataset reasons: unpinned, not a commit SHA, or unverified corpus."""
    revision = dataset.revision
    if not revision:
        return [UNPINNED_REASON]
    if not is_commit_sha(revision):
        return [f"dataset.revision {revision!r} is not a 40-character commit SHA "
                "(corpus provenance unverified)"]
    return corpus_problems(dataset, manifest)


def _keep_original(path: Path) -> Path | None:
    """Copy ``path`` to ``<stem>.pre-verify.json`` once, so the first original is never lost."""
    if not path.exists():
        return None
    backup = path.with_name(f"{path.stem}.pre-verify.json")
    if not backup.exists():
        shutil.copy2(path, backup)
    return backup


def apply_verification(
    cfg: ExperimentConfig,
    upstream: UpstreamSnapshot,
    *,
    method: str,
    requested_revision: str | None,
    library_versions: Mapping[str, str] | None = None,
    stamp_corpus: bool = True,
) -> dict[str, Any]:
    """Compare the local raw files with ``upstream``. Only if both match: write a verified download
    manifest and, when the prepared corpus was parsed from these exact files, record its
    provenance. Data files are never modified; replaced manifests are kept as
    ``*.pre-verify.json``. A failed check writes nothing."""
    from finder_lab.ingestion.finder_dataset import load_finder_records
    from finder_lab.ingestion.prepare import processed_paths

    if not is_commit_sha(upstream.revision):
        raise ProvenanceError(f"upstream revision {upstream.revision!r} is not a commit SHA")
    if is_commit_sha(requested_revision) and requested_revision != upstream.revision:
        raise ProvenanceError(
            f"resolved revision {upstream.revision} != pinned {requested_revision}")
    if (upstream.hf_repo, upstream.split) != (cfg.dataset.hf_repo, cfg.dataset.split):
        raise ProvenanceError("upstream snapshot is for a different repository or split")
    qa_path, zip_path = cfg.paths.resolve("raw_qa"), cfg.paths.resolve("raw_zip")
    assert qa_path is not None and zip_path is not None
    report: dict[str, Any] = {"revision": upstream.revision, "verified": False, "problems": [],
                              "download_manifest": None, "corpus_manifest": None}
    missing = [str(p) for p in (qa_path, zip_path) if not p.exists()]
    if missing:
        report["problems"] = [f"missing {p}" for p in missing]
        return report

    archive_sha, qa_sha = sha256_file(zip_path), sha256_file(qa_path)
    records = load_finder_records(qa_path)
    if archive_sha != upstream.archive_sha256:
        report["problems"].append(
            f"{zip_path.name} SHA-256 {archive_sha[:12]}… != upstream "
            f"{upstream.archive_sha256[:12]}… at {upstream.revision[:12]}")
    if records_sha256(records) != upstream.qa_records_sha256:
        report["problems"].append(
            f"QA records differ from split {upstream.split!r} at {upstream.revision[:12]} "
            f"(local {len(records)} records, upstream {upstream.n_records})")
    report["archive_sha256"], report["qa_sha256"] = archive_sha, qa_sha
    if report["problems"]:
        return report

    dm = verified_download_manifest(upstream, qa_sha, archive_sha, method, requested_revision,
                                    library_versions)
    dm_path = download_manifest_path(qa_path)
    report["download_manifest_backup"] = str(b) if (b := _keep_original(dm_path)) else None
    write_json(dm_path, dm)
    report["verified"], report["download_manifest"] = True, str(dm_path)

    cm_path = processed_paths(cfg)["manifest"]
    if stamp_corpus and cm_path.exists():
        cm = read_json(cm_path)
        try:
            stamped = stamp_corpus_manifest(cm, dm)
        except ProvenanceError as exc:
            report["corpus_manifest"] = {"path": str(cm_path), "stamped": False,
                                         "reason": f"{exc}; re-run `prepare`"}
        else:
            backup = _keep_original(cm_path)
            write_json(cm_path, stamped)
            report["corpus_manifest"] = {"path": str(cm_path), "stamped": True,
                                         "corpus_hash": stamped.get("corpus_hash"),
                                         "backup": str(backup) if backup else None}
    return report
