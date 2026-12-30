"""Dataset provenance: only a corpus verifiably built from the pinned FinDER commit is reportable.

The Hugging Face side is replaced by an ``UpstreamSnapshot`` built from the fixture files (or a
deliberately wrong one); nothing here touches the network.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from conftest import run_cli, write_config
from finder_lab.config import ExperimentConfig, load_config
from finder_lab.evaluation.runner import corpus_manifest, non_reportable_reasons
from finder_lab.ingestion.finder_dataset import load_finder_records
from finder_lab.ingestion.prepare import processed_paths
from finder_lab.ingestion.provenance import (
    UNPINNED_REASON,
    ProvenanceError,
    UpstreamSnapshot,
    apply_verification,
    download_manifest_path,
    is_commit_sha,
    records_sha256,
)
from finder_lab.utils.hashing import sha256_file
from finder_lab.utils.io import read_json, write_json

SHA = "0123456789abcdef0123456789abcdef01234567"
OTHER_SHA = "fedcba9876543210fedcba9876543210fedcba98"
CLEAN = {"retrieval": {"components": ["bm25"]}}  # no offline stand-ins: only dataset reasons remain


def _cfg(root: Path, revision: str | None = SHA) -> ExperimentConfig:
    extra = f"dataset:\n  revision: {revision}\n" if revision else ""
    return load_config(write_config(root, extra=extra), CLEAN)


def _upstream(cfg: ExperimentConfig, **changes) -> UpstreamSnapshot:
    """What the Hub would report if the fixture files were the pinned commit's files."""
    records = load_finder_records(cfg.paths.resolve("raw_qa"))
    snap = UpstreamSnapshot(
        hf_repo=cfg.dataset.hf_repo, revision=SHA, split=cfg.dataset.split,
        archive_filename=cfg.dataset.archive_filename,
        archive_sha256=sha256_file(cfg.paths.resolve("raw_zip")),
        archive_sha256_source="lfs_metadata", qa_records_sha256=records_sha256(records),
        n_records=len(records),
    )
    return replace(snap, **changes)


def _verify(cfg: ExperimentConfig, **changes) -> dict:
    return apply_verification(cfg, _upstream(cfg, **changes), method="test",
                              requested_revision=cfg.dataset.revision)


def _prepare(cfg_root: Path) -> dict:
    assert run_cli("prepare", "--config", cfg_root / "config.yaml") == 0
    return read_json(cfg_root / "processed" / "corpus_manifest.json")


def test_commit_sha_and_records_hash():
    assert is_commit_sha(SHA)
    assert not any(is_commit_sha(r) for r in (None, "", "main", "abc123", SHA.upper(), SHA[:-1]))
    a, b = {"_id": "1", "text": "q", "x": [1, 2]}, {"text": "r", "_id": "2"}
    # independent of record order and key order; sensitive to content
    assert records_sha256([a, b]) == records_sha256([dict(reversed(b.items())), a])
    assert records_sha256([a, b]) != records_sha256([a, {**b, "text": "s"}])


@pytest.mark.parametrize("revision", [None, "main", "abc123"])
def test_unpinned_or_non_sha_revision_is_non_reportable(workspace: Path, revision):
    cfg = _cfg(workspace, revision)
    verified_like = {"dataset_revision": revision, "provenance": {"verified": True}}
    reasons = non_reportable_reasons(cfg, verified_like)
    assert len(reasons) == 1 and "provenance unverified" in reasons[0]
    if revision is None:
        assert reasons == [UNPINNED_REASON]


def test_pinned_without_corpus_manifest_is_non_reportable(workspace: Path):
    assert non_reportable_reasons(_cfg(workspace)) == [
        "no corpus manifest (run `prepare`); corpus provenance unverified"]


def test_prepare_never_records_an_unverified_revision(workspace: Path):
    cfg = _cfg(workspace)
    manifest = _prepare(workspace)  # pinned in config, but no verified download manifest
    assert manifest["dataset_revision"] is None
    assert manifest["provenance"]["verified"] is False
    assert "prepared from revision None" in non_reportable_reasons(cfg, manifest)[0]


def test_verified_pinned_corpus_is_reportable(workspace: Path):
    cfg = _cfg(workspace)
    report = _verify(cfg)
    assert report["verified"] and report["corpus_manifest"] is None  # nothing prepared yet
    dm = read_json(download_manifest_path(cfg.paths.resolve("raw_qa")))
    assert dm["verified"] and dm["revision"] == SHA and dm["archive_upstream_sha256_source"]

    manifest = _prepare(workspace)
    assert manifest["dataset_revision"] == SHA and manifest["provenance"]["verified"]
    assert non_reportable_reasons(cfg, corpus_manifest(cfg)) == []
    # stand-in encoders still make the smoke config non-reportable on their own
    smoke = load_config(workspace / "config.yaml")
    assert non_reportable_reasons(smoke, manifest) and all(
        "stand-in" in r for r in non_reportable_reasons(smoke, manifest))

    assert run_cli("inspect-data", "--config", workspace / "config.yaml") == 0


def test_mismatched_revision_or_checksums_are_non_reportable(workspace: Path):
    cfg = _cfg(workspace)
    _verify(cfg)
    good = _prepare(workspace)

    other = _cfg(workspace, OTHER_SHA)
    assert "corpus was prepared from revision" in non_reportable_reasons(other, good)[0]

    prov = good["provenance"]
    tampered = {
        "archive": {**good, "archive_sha256": "0" * 64},
        "qa": {**good, "qa_sha256": "0" * 64},
        "upstream": {**good, "provenance": {**prov, "archive_upstream_sha256": "0" * 64}},
        "repo": {**good, "provenance": {**prov, "hf_repo": "someone/else"}},
        "unverified": {**good, "provenance": {"verified": False, "problems": ["x"]}},
    }
    for name, manifest in tampered.items():
        reasons = non_reportable_reasons(cfg, manifest)
        assert reasons, name


def test_verification_rejects_mismatched_upstream_and_writes_nothing(workspace: Path):
    cfg = _cfg(workspace)
    dm_path = download_manifest_path(cfg.paths.resolve("raw_qa"))
    bad_zip = _verify(cfg, archive_sha256="0" * 64)
    bad_qa = _verify(cfg, qa_records_sha256="0" * 64)
    assert not bad_zip["verified"] and "10-k.zip SHA-256" in bad_zip["problems"][0]
    assert not bad_qa["verified"] and "QA records differ" in bad_qa["problems"][0]
    assert not dm_path.exists()
    with pytest.raises(ProvenanceError, match="!= pinned"):
        _verify(cfg, revision=OTHER_SHA)
    with pytest.raises(ProvenanceError, match="not a commit SHA"):
        _verify(cfg, revision="main")


def test_raw_change_after_verification_unverifies_prepare(workspace: Path):
    cfg = _cfg(workspace)
    _verify(cfg)
    qa = cfg.paths.resolve("raw_qa")
    # same records, different bytes
    qa.write_text(qa.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    manifest = _prepare(workspace)
    assert manifest["dataset_revision"] is None
    assert "differs from the verified download" in manifest["provenance"]["problems"][0]


def test_verify_stamps_existing_corpus_only_on_hash_match(workspace: Path):
    cfg = _cfg(workspace)
    before = _prepare(workspace)  # prepared before provenance was established
    report = _verify(cfg)
    assert report["corpus_manifest"]["stamped"]
    after = corpus_manifest(cfg)
    assert after["dataset_revision"] == SHA and after["corpus_hash"] == before["corpus_hash"]
    assert {k: v for k, v in after.items() if k not in ("dataset_revision", "provenance")} == {
        k: v for k, v in before.items() if k not in ("dataset_revision", "provenance")}
    backup = processed_paths(cfg)["root"] / "corpus_manifest.pre-verify.json"
    assert read_json(backup) == before
    assert non_reportable_reasons(cfg, after) == []

    # a corpus parsed from other files is never stamped
    write_json(processed_paths(cfg)["manifest"], {**before, "qa_sha256": "0" * 64})
    report = _verify(cfg)
    assert report["verified"] and not report["corpus_manifest"]["stamped"]
    assert corpus_manifest(cfg)["dataset_revision"] is None


def test_verify_data_cli_is_network_gated(workspace: Path, monkeypatch, capsys):
    monkeypatch.delenv("FINDER_ALLOW_NETWORK", raising=False)
    cfg_path = write_config(workspace, extra=f"dataset:\n  revision: {SHA}\n")
    assert run_cli("verify-data", "--config", cfg_path, "--dry-run") == 0
    assert json.loads(capsys.readouterr().out)["revision"] == SHA
    assert run_cli("verify-data", "--config", cfg_path) == 2
    assert "NetworkDisabledError" in capsys.readouterr().err
    assert not download_manifest_path(workspace / "raw" / "finder_qa.jsonl").exists()
