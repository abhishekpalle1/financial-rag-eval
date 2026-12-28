"""Network-gated FinDER download (deferred step; never runs in tests or default CLI paths).

Run only on a machine permitted to reach Hugging Face, with ``FINDER_ALLOW_NETWORK=1`` and a pinned
``dataset.revision``. Outputs a local JSONL export plus the ``10-k.zip`` archive and a manifest.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from finder_lab.config import ExperimentConfig
from finder_lab.utils.env import require_network
from finder_lab.utils.hashing import sha256_file
from finder_lab.utils.io import write_json, write_jsonl


def download_finder(cfg: ExperimentConfig, allow_unpinned: bool = False) -> dict[str, Any]:  # pragma: no cover
    require_network("FinDER download from the Hugging Face Hub")
    ds_cfg = cfg.dataset
    if ds_cfg.revision is None and not allow_unpinned:
        raise ValueError("Pin dataset.revision (a commit SHA) before downloading FinDER.")

    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    ds = load_dataset(ds_cfg.hf_repo, split=ds_cfg.split, revision=ds_cfg.revision)
    qa_path = cfg.paths.resolve("raw_qa")
    write_jsonl(qa_path, (dict(row) for row in ds))

    cached = hf_hub_download(
        repo_id=ds_cfg.hf_repo,
        filename=ds_cfg.archive_filename,
        repo_type="dataset",
        revision=ds_cfg.revision,
    )
    zip_path = cfg.paths.resolve("raw_zip")
    Path(zip_path).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cached, zip_path)

    manifest = {
        "hf_repo": ds_cfg.hf_repo,
        "revision": ds_cfg.revision,
        "split": ds_cfg.split,
        "n_records": len(ds),
        "qa_sha256": sha256_file(qa_path),
        "archive_sha256": sha256_file(zip_path),
    }
    write_json(Path(qa_path).parent / "download_manifest.json", manifest)
    return manifest