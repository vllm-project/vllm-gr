# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Beam settings, checks of the prepared inputs, prediction records and run metadata shared by
``run.py`` and ``native_beam.py``.

Nothing here imports vLLM-GR, so no vLLM-GR code runs in ``native_beam.py``'s baseline.
"""

import hashlib
import json
import os
import subprocess
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchmarks.minionerec import upstream

BEAM_WIDTH = 50
DECODE_STEPS = 3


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


def load_prompts(prompts_path: Path, prepared: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Read ``prompts.json`` once, verify its digest against ``prepare.json``, and check row IDs."""
    raw = prompts_path.read_bytes()
    digest = "sha256:" + hashlib.sha256(raw).hexdigest()
    digests = prepared.get("digests")
    expected = digests.get("prompts") if isinstance(digests, Mapping) else None
    if not isinstance(expected, str) or digest != expected:
        raise SystemExit(
            f"{prompts_path} digest {digest} does not match prepare.json ({expected!r})"
        )
    document = json.loads(raw)
    if not isinstance(document, Mapping) or document.get("category") != prepared.get("category"):
        category = document.get("category") if isinstance(document, Mapping) else None
        raise SystemExit(
            f"{prompts_path} category {category!r} does not match"
            f" prepare.json ({prepared.get('category')!r})"
        )
    rows = document.get("rows")
    if not isinstance(rows, list) or not rows:
        raise SystemExit(f"{prompts_path} must hold a non-empty 'rows' list")
    if "rows" in prepared and (type(prepared["rows"]) is not int or len(rows) != prepared["rows"]):
        raise SystemExit(
            f"{prompts_path} has {len(rows)} rows, expected {prepared['rows']!r} from prepare.json"
        )
    for i, entry in enumerate(rows):
        row_id = entry.get("row") if isinstance(entry, Mapping) else None
        if type(row_id) is not int or row_id != i:
            raise SystemExit(f"{prompts_path} entry {i} has row {row_id!r}, expected {i}")
    return rows


def _rank_key(score: float) -> float:
    return score if score == score else float("-inf")  # NaN ranks last


def row_record(
    row: int, target: str, prompt: list[int], output: Any, tokenizer: Any, catalog_sids: set[str]
) -> dict:
    """One prediction record from a ``beam_search`` output (``evaluate.py`` shape plus extras).

    Beams are ranked by ``cum_logprob``, highest first; equal scores keep the engine's order.
    ``reordered`` says whether that ranking differs from the order the engine returned.
    """
    beams: list[tuple[list[int], float]] = []
    for seq in output.sequences:
        full = [int(t) for t in seq.tokens]
        if full[: len(prompt)] != prompt or len(full) != len(prompt) + DECODE_STEPS:
            raise RuntimeError(f"row {row}: output does not extend its prompt by 3 tokens")
        beams.append((full[-DECODE_STEPS:], float(seq.cum_logprob)))
    ranked = sorted(beams, key=lambda beam: _rank_key(beam[1]), reverse=True)
    predict = ["".join(tokenizer.convert_ids_to_tokens(ids)) for ids, _ in ranked]
    return {
        "row": row,
        "output": target + "\n",
        "predict": predict,
        "ids": [ids for ids, _ in ranked],
        "scores": [score for _, score in ranked],
        "invalid": sum(sid not in catalog_sids for sid in predict),
        "unique": len(set(predict)),
        "reordered": [ids for ids, _ in ranked] != [ids for ids, _ in beams],
    }


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_command(cmd: list[str]) -> str | None:
    """The command's stripped stdout, or None when it fails or prints nothing."""
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError:  # tool not installed
        return None
    return out.stdout.strip() or None if out.returncode == 0 else None


def gpu_info() -> dict:
    """The GPU this process uses. Call it after the engine has started: it initialises CUDA."""
    import torch

    smi = ["nvidia-smi", "-i", "0", "--query-gpu=driver_version", "--format=csv,noheader"]
    return {
        "name": torch.cuda.get_device_name(0),  # nvidia-smi ignores CUDA_VISIBLE_DEVICES
        "driver": run_command(smi),  # the same for every GPU of the host
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
