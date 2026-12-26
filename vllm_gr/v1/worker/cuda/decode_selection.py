# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Calibrate exact CUDA vocabulary selection before Decode graph capture."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import median
from typing import TypeVar

import torch
from vllm.triton_utils import triton

from vllm_gr.logger import init_logger
from vllm_gr.ops.cuda.unconstrained_topk_mcap import (
    LOCAL_TILE_SIZE,
    FlashSelectionUnavailable,
    MCarryTopKScratch,
    allocate_mcap_topk_scratch,
    flash_shape_supported,
    flash_slice_supported,
    flash_supported,
    full_selection_layout,
    repair_emit,
    rescore_full_candidates,
    stream_slice,
    unconstrained_topk_mcap_out,
)
from vllm_gr.v1.worker.cuda.head_projection import project_slices
from vllm_gr.v1.worker.cuda.slice_order_cache import (
    _cache_disabled,
    _save,
    _weight_digest,
)

logger = init_logger(__name__)


@dataclass(frozen=True)
class DecodeSelection:
    keep: int
    buffered: bool = False
    backend: str = "i64"

    def bind(
        self, scratch: MCarryTopKScratch, storage: torch.Tensor, rows: int, cols: int
    ) -> MCarryTopKScratch:
        """Reuse the projection destination for sanitization, never a second matrix."""
        shared = None
        if self.backend == "flash":
            shared = storage.view(-1)[: rows * scratch.vocab_size].view(rows, scratch.vocab_size)
        elif self.backend == "flash_wide":
            shared = buffered_logits(storage, rows, cols, scratch.vocab_size)
        return replace(scratch, select=self.backend, flash_logits=shared)


def _flash_choices(
    rows: int, vocab: int, k: int, keep: int, cols: int, buffered: bool
) -> list[DecodeSelection]:
    """Restrict each kernel to shapes that can actually execute it."""
    if cols == vocab:
        return (
            [DecodeSelection(keep, backend="flash")]
            if flash_shape_supported(rows, vocab, k)
            else []
        )
    result = []
    if buffered and flash_shape_supported(rows, vocab, k):
        result.append(DecodeSelection(keep, buffered=True, backend="flash_wide"))
    if flash_slice_supported(rows, k) and flash_shape_supported(rows, cols, k):
        result.append(DecodeSelection(keep, backend="flash_sliced"))
    return result


def select_projected_tiles(
    hidden: torch.Tensor,
    transposed: torch.Tensor,
    tile: torch.Tensor,
    temperatures: torch.Tensor,
    scratch: MCarryTopKScratch,
    candidates: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    counts: torch.Tensor,
    *,
    full: torch.Tensor | None = None,
    order: tuple[int, ...] | None = None,
    allow_inplace_flash: bool = False,
    require_flash: bool = False,
) -> None:
    """Preserve GEMM shapes, output strides and the streaming reduction tree."""
    rows = hidden.shape[0]
    k = scratch.top_k
    for index, (start, part) in enumerate(project_slices(hidden, transposed, tile, order=order)):
        if full is None:
            stream_slice(
                part,
                temperatures,
                k,
                scratch,
                rows,
                tile_offset=start // LOCAL_TILE_SIZE,
                first=index == 0,
                allow_inplace_flash=allow_inplace_flash,
                require_flash=require_flash,
            )
        else:
            # Writing the GEMM straight into this view would change its stride.
            full[:, start : start + part.shape[1]].copy_(part)
    if full is None:
        repair_emit(rows, k, scratch, *candidates, counts)
    else:
        unconstrained_topk_mcap_out(
            full,
            temperatures,
            k,
            scratch,
            *candidates,
            counts,
            unit_temperature=True,
            require_flash=require_flash,
            streaming=True,
        )


def buffered_logits(storage: torch.Tensor, rows: int, cols: int, vocab: int) -> torch.Tensor:
    # The first rows * cols elements are the original compact GEMM destination.
    return storage.view(-1)[rows * cols : rows * (cols + vocab)].view(rows, vocab)


def selection_cache(
    head: torch.nn.Module, device: torch.device, width: int, model_name: str
) -> Path | None:
    """Bind calibration hints to the exact head, hardware and kernel ABI."""
    if _cache_disabled() or not isinstance(head, torch.nn.Module):
        return None
    root = Path(os.environ.get("XDG_CACHE_HOME") or "~/.cache").expanduser()
    if not root.is_absolute():
        return None
    digest = _weight_digest(head)
    if digest is None:
        return None
    from blake3 import blake3

    props = torch.cuda.get_device_properties(device)
    key = (
        "decode-selection-v3",
        digest,
        model_name,
        width,
        props.name,
        props.major,
        props.minor,
        props.multi_processor_count,
        props.total_memory,
        torch.__version__,
        torch.version.cuda,
        triton.__version__,
    )
    return root / "vllm_gr" / "decode_selection" / blake3(repr(key).encode()).hexdigest()


def _read_choice(path: Path, choices: list[DecodeSelection]) -> DecodeSelection | None:
    try:
        with path.open("rb") as stream:
            data = stream.read(16)
        if data.endswith(b"\n") and data[:-1].isdigit():
            return choices[int(data)]
    except (OSError, IndexError):
        pass
    return None


_Choice = TypeVar("_Choice")


def fastest_cuda(
    choices: list[_Choice],
    run: Callable[[_Choice], None],
    device: torch.device,
    label: str,
) -> _Choice:
    """Interleave warmed choices and synchronize only at worker startup."""
    stream = torch.cuda.current_stream(device)
    events: dict[_Choice, list[tuple[torch.Event, torch.Event]]] = {
        choice: [] for choice in choices
    }
    for choice in choices:
        run(choice)
    for i in range(5):
        offset = i % len(choices)
        for choice in choices[offset:] + choices[:offset]:
            start = torch.Event(device=device, enable_timing=True)
            end = torch.Event(device=device, enable_timing=True)
            start.record(stream)
            run(choice)
            end.record(stream)
            events[choice].append((start, end))
    stream.synchronize()
    timings = {
        choice: median(a.elapsed_time(b) for a, b in pairs) for choice, pairs in events.items()
    }
    best = min(choices, key=timings.__getitem__)
    logger.info(
        "CUDA Beam %s median_ms=%s selected=%s",
        label,
        {str(c): round(ms, 5) for c, ms in timings.items()},
        best,
    )
    return best


def _fastest(
    candidates: list[DecodeSelection],
    run: Callable[[DecodeSelection], None],
    outputs: tuple[torch.Tensor, ...],
    hint: Path | None = None,
    label: str = "vocabulary",
) -> DecodeSelection:
    """Compare all bytes outside timing, then interleave warmed event pairs."""
    reference = candidates[0]
    cached = _read_choice(hint, candidates) if hint is not None else None
    run(reference)
    if cached == reference:
        logger.info("CUDA Beam %s cached=%s", label, reference)
        return reference
    expected = tuple(t.clone() for t in outputs)
    eligible = [reference]
    order = candidates[1:]
    if cached is not None:
        order.remove(cached)
        order.insert(0, cached)
    for choice in order:
        try:
            run(choice)
        except (
            torch.OutOfMemoryError,
            triton.runtime.errors.OutOfResources,
            FlashSelectionUnavailable,
            NotImplementedError,
        ) as error:
            logger.warning("Skipping unsupported Decode selection %s: %s", choice, error)
            continue
        if all(
            torch.equal(actual.view(torch.uint8), want.view(torch.uint8))
            for actual, want in zip(outputs, expected, strict=True)
        ):
            if choice == cached:
                logger.info("CUDA Beam %s cached=%s", label, choice)
                return choice
            eligible.append(choice)
        else:
            logger.warning("Discarding CUDA Decode selection with unequal outputs: %s", choice)
    if len(eligible) == 1:
        return reference

    best = fastest_cuda(eligible, run, outputs[0].device, label)
    if hint is not None:
        _save(hint, candidates.index(best))
    return best


@torch.inference_mode()
def calibrate_selection(
    transposed: torch.Tensor,
    storage: torch.Tensor,
    rows: int,
    cols: int,
    k: int,
    reference_keep: int,
    cache: Path | None = None,
    *,
    full_logits: bool = False,
    label: str = "Decode",
) -> DecodeSelection:
    """Benchmark the variable work for a fixed projection geometry."""
    device = transposed.device
    hidden_size, vocab = transposed.shape
    generator = torch.Generator(device=device).manual_seed(5537)
    hidden = torch.randn(
        (rows, hidden_size), device=device, dtype=transposed.dtype, generator=generator
    )
    tile = storage.view(-1)[: rows * cols].view(rows, cols)
    full = None
    if full_logits:
        # Projection is identical for all choices. Produce the input once.
        torch.mm(hidden, transposed, out=tile)
    elif storage.numel() >= rows * (cols + vocab):
        full = buffered_logits(storage, rows, cols, vocab)
    temperatures = torch.ones(rows, device=device, dtype=torch.float32)
    ids = torch.empty((rows, k), device=device, dtype=torch.int32)
    outputs = (
        ids,
        torch.empty_like(ids, dtype=torch.float32),
        torch.empty_like(ids, dtype=torch.bool),
    )
    counts = torch.empty(rows, device=device, dtype=torch.int32)
    keeps = dict.fromkeys((reference_keep, 4, 8, 16, 32))
    choices = []
    scratch: dict[int, MCarryTopKScratch] = {}
    reference = full_selection_layout(vocab, k, reference_keep)
    for keep in keeps:
        if keep != reference_keep:
            if keep > k or keep * (-(-vocab // LOCAL_TILE_SIZE)) < k:
                continue
            if full_logits:
                # Keep the reference tile order and local reduction tree.
                layout = full_selection_layout(vocab, k, keep)
                if layout[0] == reference[0] or layout[1:3] != reference[1:3]:
                    logger.debug(
                        "CUDA Beam %s skip keep=%d: duplicate or different tile reduction",
                        label,
                        keep,
                    )
                    continue
        choices.append(DecodeSelection(keep))
        if full is not None:
            choices.append(DecodeSelection(keep, buffered=True))

    flash = _flash_choices(rows, vocab, k, reference_keep, cols, full is not None)
    backend_key = "i64"
    if flash and flash_supported(device):
        # The first slice seeds the exact winners. Retention still affects
        # pruning and repair on every remaining slice.
        if any(c.backend == "flash_sliced" for c in flash):
            flash.extend(replace(c, backend="flash_sliced") for c in choices[1:] if not c.buffered)
        choices.extend(flash)
        try:
            backend_key = "flash-" + version("flashinfer-python")
        except PackageNotFoundError:
            # An unversioned local FlashInfer build has no stable cache identity.
            cache = None
    bound: dict[DecodeSelection, MCarryTopKScratch] = {}

    def run(choice: DecodeSelection) -> None:
        if choice.keep not in scratch:
            scratch[choice.keep] = allocate_mcap_topk_scratch(
                rows, vocab, k, device, keep_limit=choice.keep, select="i64"
            )
        if choice not in bound:
            bound[choice] = choice.bind(scratch[choice.keep], storage, rows, cols)
        active = bound[choice]
        require_flash = choice.backend != "i64"
        if full_logits:
            unconstrained_topk_mcap_out(
                tile,
                temperatures,
                k,
                active,
                *outputs,
                counts,
                unit_temperature=True,
                require_flash=require_flash,
            )
            if choice.keep != reference_keep:
                rescore_full_candidates(tile, active, *outputs, reference_keep)
            return
        select_projected_tiles(
            hidden,
            transposed,
            tile,
            temperatures,
            active,
            outputs,
            counts,
            full=full if choice.buffered else None,
            allow_inplace_flash=choice.backend == "flash_sliced",
            require_flash=require_flash,
        )

    hint = None
    if cache is not None:
        hint = cache / (
            f"{label}-{rows}-{k}-{cols}-{reference_keep}-{int(full is not None)}-{backend_key}.hint"
        )
    return _fastest(
        choices, run, (*outputs, counts), hint, f"{label} rows={rows} K={k} vocab={vocab}"
    )


def calibrate_workspace(
    head: torch.nn.Module,
    model_name: str,
    transposed: torch.Tensor,
    storage: torch.Tensor,
    batches: tuple[int, ...],
    width: int,
    k: int,
    combine: bool,
    streamed: dict[int, int],
) -> dict[tuple[int, int], DecodeSelection]:
    """Share one plan between intermediate and terminal candidate generation."""
    cache = selection_cache(head, transposed.device, width, model_name)
    result = {}
    vocab = transposed.shape[1]
    for batch in batches:
        for rows, top_k, stage in ((batch, width, "Prefill"), (batch * width, k, "Decode")):
            if (rows, top_k) in result or rows * streamed.get(rows, vocab) > storage.numel():
                continue
            cols = streamed.get(rows, vocab)
            reference = 16 if combine and top_k == 1024 else 8
            label = stage + ("-stream" if rows in streamed else "-full")
            try:
                choice = calibrate_selection(
                    transposed,
                    storage,
                    rows,
                    cols,
                    top_k,
                    reference,
                    cache,
                    full_logits=rows not in streamed,
                    label=label,
                )
            except (torch.OutOfMemoryError, triton.runtime.errors.OutOfResources) as error:
                logger.warning("Skipping CUDA Beam %s rows=%d K=%d: %s", label, rows, top_k, error)
                continue
            result[rows, top_k] = choice
            logger.info(
                "CUDA Beam on %s: %s B=%d W=%d K=%d cols=%d keep=%d buffered=%s backend=%s",
                torch.cuda.get_device_name(transposed.device),
                label,
                batch,
                width,
                top_k,
                cols,
                choice.keep,
                choice.buffered,
                choice.backend,
            )
    return result
