# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Persist a preferred first vocabulary slice per loaded model and Decode geometry."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import torch

from vllm_gr.logger import init_logger

logger = init_logger(__name__)

# Decode step, projection rows, K, vocabulary size and slice width.
SliceKey = tuple[int, int, int, int, int]


def _weight_digest(model: torch.nn.Module) -> str | None:
    # Hash the actual loaded parameters, including the backbone. A checkpoint
    # path, parameter addresses and the head alone all survive some updates.
    from blake3 import blake3

    digest = blake3(max_threads=4)
    for name, tensor in model.named_parameters():
        if tensor.is_meta or not tensor.is_contiguous():
            return None
        digest.update(f"{name}:{tensor.dtype}:{tuple(tensor.shape)}\n".encode())
        data = tensor.detach().view(-1).view(torch.uint8)
        for chunk in data.split(16 << 20):
            digest.update(chunk.cpu().numpy())
    return digest.hexdigest()


def _save(path: Path, index: int) -> None:
    # Separate files avoid read-modify-write races across steps or shapes.
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            temporary = Path(tmp.name)
            tmp.write(f"{index}\n".encode())
        os.replace(temporary, path)
    except OSError as exc:
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink()
        logger.warning("Could not persist Beam slice calibration: %s", exc)


class SliceOrderCache:
    """Read small hints at model load. Only the calibration transition queues I/O."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.hints: dict[str, int] = {}
        self._writer: ThreadPoolExecutor | None = None
        for path in directory.glob("*.hint"):
            try:
                if not path.is_file():
                    continue
                with path.open("rb") as stream:
                    raw = stream.read(32)
                index = int(raw)
                if raw == f"{index}\n".encode():
                    self.hints[path.stem] = index
            except (OSError, ValueError):
                continue

    def lookup(self, key: SliceKey) -> int | None:
        return self.hints.get("-".join(map(str, key)))

    def save(self, key: SliceKey, index: int) -> None:
        if self._writer is None:
            self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gr-slice")
        name = "-".join(map(str, key))
        try:
            self._writer.submit(_save, self.directory / f"{name}.hint", index)
        except RuntimeError as exc:
            logger.warning("Could not queue Beam slice calibration: %s", exc)

    def drain(self) -> None:
        if self._writer is not None:
            self._writer.shutdown()
            self._writer = None


def prepare_slice_cache(runner: Any) -> None:
    """Run after a complete load or in-place reload, outside graph capture."""
    from vllm_gr.config.models import ConstraintMode, configured_constraint_mode
    from vllm_gr.v1.beam.admission import beam_execution_batch_limit
    from vllm_gr.v1.worker.cuda.head_projection import (
        SLICE_AUTO,
        head_slice_plan,
        unconstrained_head_weight,
    )
    from vllm_gr.v1.worker.gr_context import _get_gr_config
    from vllm_gr.v1.worker.lm_head_cache import invalidate_slice_orders

    cfg = _get_gr_config(runner)
    settings = cfg.deployment
    if (
        settings.topk_select != "flash_sliced"
        or settings.head_slice != "auto"
        or cfg.beam_max_width is None
        or cfg.beam_max_decode_steps <= 1
        or configured_constraint_mode(cfg) is not ConstraintMode.NONE
    ):
        return
    weight = unconstrained_head_weight(runner)
    if weight is None:
        return
    # Eager Decode also admits batches outside the graph capture list.
    # With more rows the automatic plan can only shrink its column tile,
    # so the largest admitted shape covers all smaller ones for eligibility.
    limit = beam_execution_batch_limit(runner.vllm_config.scheduler_config)
    sliced, _ = head_slice_plan(
        limit * cfg.beam_max_width,
        weight.shape[0],
        weight.element_size(),
        SLICE_AUTO,
        settings.head_slice_min_rows,
        int(settings.head_slice_max_mb * 2**20),
    )
    if not sliced:
        return
    model = runner.get_model()
    head = model.lm_head
    # Finish queued writes before rescanning a possibly identical weight digest.
    invalidate_slice_orders(head)
    try:
        root = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
        if not os.path.isabs(root):
            return
        digest = _weight_digest(model)
        if digest is None:
            return
        cache = SliceOrderCache(Path(root) / "vllm_gr" / "slice_orders" / "v1" / digest)
    except (ImportError, OSError) as exc:
        logger.warning("Could not restore Beam slice calibration: %s", exc)
        return
    head._gr_slice_cache = cache
    logger.info("Loaded %d Beam slice calibration hints", len(cache.hints))
