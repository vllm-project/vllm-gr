# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Beam settings, prediction records and run metadata shared by ``run.py`` and
``native_beam.py``.

Nothing here imports vLLM-GR, so no vLLM-GR code runs in ``native_beam.py``'s baseline.
"""

import os
import subprocess
from datetime import datetime, timezone
from typing import Any

BEAM_WIDTH = 50
DECODE_STEPS = 3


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
