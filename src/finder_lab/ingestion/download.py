"""Network-gated FinDER download and provenance verification (never runs in tests).

Run only on a machine permitted to reach Hugging Face, with ``FINDER_ALLOW_NETWORK=1``, a pinned
``dataset.revision`` (40-character commit SHA) and, because FinDER is gated, an ``HF_TOKEN`` (or
``hf auth login``) for an account that has accepted the dataset terms.

* ``download_finder`` fetches the QA split and ``10-k.zip`` at the pinned commit, then verifies
  them.
* ``verify_existing`` checks raw files that are already on disk against the pinned commit without
  replacing them (the QA split is re-read from the Hub; the archive is compared with the LFS SHA-256
  from the Hub metadata, so the archive is normally not downloaded again).

The hash checks themselves are offline and tested in ``ingestion/provenance.py``.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from finder_lab.config import DatasetConfig, ExperimentConfig
from finder_lab.ingestion.provenance import (
    ProvenanceError,
    UpstreamSnapshot,
    apply_verification,
    is_commit_sha,
    records_sha256,
)
from finder_lab.utils.env import require_network
from finder_lab.utils.hashing import sha256_file
from finder_lab.utils.io import write_jsonl


def _library_versions() -> dict[str, str]:  # pragma: no cover
    import datasets
    import huggingface_hub

    return {"datasets": datasets.__version__, "huggingface_hub": huggingface_hub.__version__}


def resolve_revision(  # pragma: no cover
    ds_cfg: DatasetConfig, revision: str | None
) -> tuple[str, str | None]:
    """Resolve ``revision`` (``None`` = default branch) to its commit SHA; also return the archive's
    upstream SHA-256 from the LFS metadata when the Hub reports it."""
    from huggingface_hub import HfApi

    info = HfApi().dataset_info(ds_cfg.hf_repo, revision=revision, files_metadata=True)
    lfs_sha = None
    for sibling in info.siblings or []:
        if sibling.rfilename == ds_cfg.archive_filename and sibling.lfs is not None:
            lfs = sibling.lfs
            lfs_sha = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
    if not is_commit_sha(info.sha):
        raise ProvenanceError(f"Hub returned {info.sha!r} for {revision!r}, not a commit SHA")
    return info.sha, lfs_sha


def _load_split(ds_cfg: DatasetConfig, sha: str) -> list[dict[str, Any]]:  # pragma: no cover
    from datasets import load_dataset

    return [dict(row) for row in load_dataset(ds_cfg.hf_repo, split=ds_cfg.split, revision=sha)]


def _hub_archive(ds_cfg: DatasetConfig, sha: str) -> str:  # pragma: no cover
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=ds_cfg.hf_repo, filename=ds_cfg.archive_filename,
                           repo_type="dataset", revision=sha)


def _snapshot(ds_cfg: DatasetConfig, sha: str, archive_sha: str, source: str,
              records: list[dict[str, Any]]) -> UpstreamSnapshot:
    return UpstreamSnapshot(
        hf_repo=ds_cfg.hf_repo, revision=sha, split=ds_cfg.split,
        archive_filename=ds_cfg.archive_filename, archive_sha256=archive_sha,
        archive_sha256_source=source, qa_records_sha256=records_sha256(records),
        n_records=len(records),
    )


def _require_pin(ds_cfg: DatasetConfig, allow_unpinned: bool) -> None:
    if is_commit_sha(ds_cfg.revision) or (ds_cfg.revision is None and allow_unpinned):
        return
    raise ProvenanceError(
        "Pin dataset.revision to a 40-character commit SHA of "
        f"{ds_cfg.hf_repo} (got {ds_cfg.revision!r}); see README 'Dataset provenance'."
    )


def download_finder(  # pragma: no cover
    cfg: ExperimentConfig, allow_unpinned: bool = False
) -> dict[str, Any]:
    """Download the pinned commit and write a verified ``download_manifest.json``.

    ``allow_unpinned`` downloads the default branch's current commit; the resolved SHA is recorded
    but runs stay non-reportable until ``dataset.revision`` pins that SHA."""
    require_network("FinDER download from the Hugging Face Hub")
    ds_cfg = cfg.dataset
    _require_pin(ds_cfg, allow_unpinned)
    sha, lfs_sha = resolve_revision(ds_cfg, ds_cfg.revision)

    records = _load_split(ds_cfg, sha)
    qa_path, zip_path = cfg.paths.resolve("raw_qa"), cfg.paths.resolve("raw_zip")
    assert qa_path is not None and zip_path is not None
    write_jsonl(qa_path, records)
    cached = _hub_archive(ds_cfg, sha)
    Path(zip_path).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cached, zip_path)

    if lfs_sha:
        archive_sha, source = lfs_sha, "lfs_metadata"
    else:
        archive_sha, source = sha256_file(cached), "hub_download"
    report = apply_verification(
        cfg, _snapshot(ds_cfg, sha, archive_sha, source, records), method="download",
        requested_revision=ds_cfg.revision, library_versions=_library_versions(),
    )
    if not report["verified"]:
        raise ProvenanceError(
            "downloaded files failed verification: " + "; ".join(report["problems"]))
    return report


def verify_existing(  # pragma: no cover
    cfg: ExperimentConfig, stamp_corpus: bool = True
) -> dict[str, Any]:
    """Verify raw files already on disk against the pinned commit (never replaces them)."""
    require_network("FinDER provenance check against the Hugging Face Hub")
    ds_cfg = cfg.dataset
    _require_pin(ds_cfg, allow_unpinned=False)
    sha, lfs_sha = resolve_revision(ds_cfg, ds_cfg.revision)
    records = _load_split(ds_cfg, sha)
    if lfs_sha:
        archive_sha, source = lfs_sha, "lfs_metadata"
    else:
        archive_sha, source = sha256_file(_hub_archive(ds_cfg, sha)), "hub_download"
    return apply_verification(
        cfg, _snapshot(ds_cfg, sha, archive_sha, source, records), method="verify-data",
        requested_revision=ds_cfg.revision, library_versions=_library_versions(),
        stamp_corpus=stamp_corpus,
    )
