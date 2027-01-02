# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Checks of the prepared inputs."""

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from benchmarks.minionerec import upstream


def check_model(model_dir: Path, prepared: Mapping[str, Any]) -> None:
    """Check the file allowlist, the prepared config and the pinned weights before startup."""
    category = prepared.get("category")
    if not isinstance(category, str) or category not in upstream.WEIGHTS_SHA256:
        raise SystemExit(f"unknown category {category!r} in prepare.json")
    if model_dir.is_symlink() or not model_dir.is_dir():
        raise SystemExit(f"{model_dir} must be a real directory written by prepare.py")
    allowed = frozenset(upstream.CHECKPOINT_FILES)
    unexpected = sorted(
        entry.name
        for entry in model_dir.iterdir()
        if entry.name not in allowed or not entry.is_file()
    )
    if unexpected:
        raise SystemExit(f"{model_dir} has unexpected entries: {', '.join(unexpected)}")
    config_path = model_dir / "config.json"
    if config_path.is_symlink() or not config_path.is_file():
        raise SystemExit(f"{config_path} must be a regular file written by prepare.py")
    digests = prepared.get("digests")
    expected = digests.get("config") if isinstance(digests, Mapping) else None
    config = config_path.read_bytes()
    if expected != "sha256:" + hashlib.sha256(config).hexdigest():
        raise SystemExit(
            f"{config_path} digest does not match prepare.json. Run prepare.py in a fresh work folder."
        )
    if json.loads(config).get("use_cache", True) is None:
        raise SystemExit(f"{config_path} leaves use_cache null")
    weights_path = model_dir / "model.safetensors"
    if not weights_path.is_file():
        raise SystemExit(f"{weights_path} is missing")
    digest = upstream.file_sha256(weights_path)
    expected = digests.get("weights") if isinstance(digests, Mapping) else None
    if expected != f"sha256:{digest}":
        raise SystemExit(
            f"{weights_path} digest sha256:{digest} does not match prepare.json ({expected!r})"
        )
    if digest != upstream.WEIGHTS_SHA256[category]:
        raise SystemExit(
            f"{weights_path} has SHA-256 {digest}: not the pinned"
            f" {upstream.HF_REPO}@{upstream.HF_REVISION} weights"
        )
