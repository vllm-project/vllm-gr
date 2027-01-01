# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CUDA Graph capture and replay for fixed-width Decode Beam selection."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING

import torch

from vllm_gr.logger import init_logger
from vllm_gr.v1.worker.cudagraph_capture import is_recoverable_capture_error

logger = init_logger(__name__)

if TYPE_CHECKING:
    from vllm_gr.ops.cuda.beam_radix_topk import BeamRadixScratch
    from vllm_gr.ops.cuda.beam_selection import BeamSelectionScratch


_InputSignature = tuple[int, torch.Size, tuple[int, ...], torch.dtype, torch.device]


def _input_signature(tensor: torch.Tensor) -> _InputSignature:
    return tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype, tensor.device


@dataclass(frozen=True, slots=True)
class BeamSelectionGraph:
    """A startup capture bound to one persistent candidate workspace row."""

    graph: torch.cuda.CUDAGraph
    inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    scratch: BeamSelectionScratch | BeamRadixScratch
    outputs: tuple[torch.Tensor, torch.Tensor, int]
    _input_signatures: tuple[_InputSignature, ...] = field(init=False)

    def __post_init__(self) -> None:
        parents, scores, mask = self.inputs
        # Keep the captured storage alive independently of changes to caller tensor metadata.
        inputs = (parents.detach(), scores.detach(), mask.detach())
        object.__setattr__(self, "inputs", inputs)
        object.__setattr__(self, "_input_signatures", tuple(map(_input_signature, inputs)))

    @classmethod
    def capture(
        cls,
        parent_scores: torch.Tensor,
        local_scores: torch.Tensor,
        candidate_mask: torch.Tensor,
        scratch: BeamSelectionScratch | BeamRadixScratch,
    ) -> BeamSelectionGraph | None:
        from vllm_gr.ops.cuda.beam_radix_topk import beam_radix_topk_out
        from vllm_gr.ops.cuda.beam_selection import (
            BeamSelectionScratch,
            _hierarchical_topk_out,
        )

        beam_width, candidate_width = local_scores.shape
        device = local_scores.device
        inputs = (parent_scores, local_scores, candidate_mask)
        args = (*inputs, 1, beam_width, candidate_width, beam_width)
        if isinstance(scratch, BeamSelectionScratch):
            select = partial(_hierarchical_topk_out, *args, scratch, mask_invalid_indices=True)
        else:
            select = partial(beam_radix_topk_out, *args, scratch, mask_invalid_indices=True)
        stream = torch.cuda.current_stream(device)
        side = torch.cuda.Stream(device=device)  # type: ignore[no-untyped-call]
        side.wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(side):
            # The startup workspace has no live candidates. An empty mask
            # warms compilation without reading the uninitialized scores.
            try:
                candidate_mask.zero_()
                select()
            except Exception:
                # A later warmup kernel can fail after earlier writes were queued.
                # The next selector reuses this mask and waits on the caller.
                stream.wait_stream(side)
                raise
            try:
                with torch.cuda.graph(graph, stream=side):
                    # The final hierarchical merge can land in either scratch
                    # buffer, with a row stride larger than the number of winners.
                    outputs = select()
            except RuntimeError as error:
                if not is_recoverable_capture_error(error):
                    raise
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(
                        "Beam selection capture did not leave capture mode"
                    ) from error
                torch.accelerator.synchronize(device)
                return None
        stream.wait_stream(side)
        return cls(graph, inputs, scratch, outputs)

    def replay(
        self,
        parent_scores: torch.Tensor,
        local_scores: torch.Tensor,
        candidate_mask: torch.Tensor,
        *,
        selection_width: int,
    ) -> tuple[torch.Tensor, torch.Tensor, int] | None:
        if selection_width != self.inputs[1].shape[0] or torch.cuda.is_current_stream_capturing():
            return None
        if any(
            _input_signature(live) != bound
            for live, bound in zip(
                (parent_scores, local_scores, candidate_mask), self._input_signatures, strict=True
            )
        ):
            return None
        self.graph.replay()
        return self.outputs


@torch.inference_mode()
def calibrate_group(
    parent_scores: torch.Tensor,
    local_scores: torch.Tensor,
    mask: torch.Tensor,
    hierarchical: BeamSelectionScratch,
    radix: BeamRadixScratch,
    *,
    capture: bool,
    terminal: bool = False,
) -> tuple[bool, BeamSelectionGraph | None]:
    """Time one request, matching serial workspace execution for every batch."""
    from vllm.triton_utils import triton

    from vllm_gr.ops.cuda.beam_radix_topk import beam_radix_topk_out
    from vllm_gr.ops.cuda.beam_selection import _hierarchical_topk_out
    from vllm_gr.v1.worker.cuda.selection_timing import fastest_cuda

    if terminal and capture:
        raise ValueError("Terminal Beam ranking does not support graph capture")
    width, k = local_scores.shape
    device = local_scores.device
    inputs = parent_scores, local_scores, mask
    if terminal:
        args = (parent_scores[:1], local_scores, None, 1, 1, width * k, width)
    else:
        args = (*inputs, 1, width, k, width)
    graphs: dict[str, BeamSelectionGraph] = {}
    if capture:
        for name, scratch in (("hierarchical", hierarchical), ("radix", radix)):
            try:
                captured = BeamSelectionGraph.capture(*inputs, scratch)
            except triton.runtime.errors.OutOfResources as error:
                logger.warning("CUDA Beam graph %s unavailable: %s", name, error)
                continue
            if captured is not None:
                graphs[name] = captured
        if not graphs:
            return False, None

    def run(name: str) -> tuple[torch.Tensor, torch.Tensor, int]:
        if capture:
            graph = graphs[name]
            graph.graph.replay()
            return graph.outputs
        if name == "radix":
            return beam_radix_topk_out(*args, radix, mask_invalid_indices=not terminal)
        return _hierarchical_topk_out(*args, hierarchical, mask_invalid_indices=not terminal)

    def live(result: tuple[torch.Tensor, torch.Tensor, int]) -> tuple[torch.Tensor, ...]:
        # Ignore unused columns in the hierarchical ping-pong allocation.
        return tuple(t.reshape(-1)[:width].view(torch.uint8) for t in result[:2])

    def validate(choices: list[str], *, cutoff: bool = False) -> list[str]:
        try:
            ref = _hierarchical_topk_out(*args, hierarchical, mask_invalid_indices=not terminal)
        except triton.runtime.errors.OutOfResources as error:
            raise RuntimeError(
                "CUDA Beam hierarchical reference unavailable for calibration"
            ) from error
        if cutoff and ref[1][0, width - 1].item() != width - 1:
            raise RuntimeError("CUDA Beam hierarchical reference violated cutoff tie order")
        expected = tuple(x.clone() for x in live(ref))
        outputs = (
            {name: graph.outputs[:2] for name, graph in graphs.items()}
            if capture
            else {"hierarchical": ref[:2], "radix": (radix.scores, radix.indices)}
        )
        passed = []
        for name in choices:
            scores, indices = outputs[name]
            # Replay can alias the reference. Invalidate only the W live outputs
            # outside timing so a missing write cannot pass validation.
            scores[0, :width].fill_(float("nan"))
            indices[0, :width].fill_(-2)
            try:
                got = live(run(name))
            except (torch.OutOfMemoryError, triton.runtime.errors.OutOfResources) as error:
                logger.warning("CUDA Beam group %s unavailable: %s", name, error)
                continue
            if all(torch.equal(x, y) for x, y in zip(expected, got, strict=True)):
                passed.append(name)
            else:
                logger.warning("Discarding CUDA Beam group %s: unequal scores or indices", name)
        return passed

    eligible = list(graphs) if capture else ["hierarchical", "radix"]
    if k > 1:
        # W-1 scores outrank two zeros. The lower flat index must win, even
        # when the final candidate lies in a different tile.
        parent_scores.zero_()
        mask.fill_(True)
        flat = local_scores.view(-1)
        flat.fill_(-1)
        torch.arange(width - 1, -1, -1, out=flat[:width])
        flat[-1] = 0
        eligible = validate(eligible, cutoff=True)
        if not eligible:
            return False, None

    # Refill the same bound storage for validation and timing. The synthetic
    # cutoff case must not affect the distribution used to measure performance.
    gen = torch.Generator(device=device).manual_seed(5537)
    parent_scores.normal_(generator=gen)
    local_scores.normal_(generator=gen)
    local_scores[::4, 0] = 0
    parent_scores[::4] = 0
    if terminal:
        parent_scores.zero_()
        local_scores.view(-1)[::17] = -float("inf")
    mask.fill_(True)
    mask.view(-1)[::17] = False
    eligible = validate(eligible)
    if not eligible:
        return False, None
    mode = "replay" if capture else ("terminal" if terminal else "eager")

    def measure(name: str) -> None:
        run(name)

    best = fastest_cuda(eligible, measure, device, f"group {mode} W={width} K={k}")
    return best == "radix", graphs.get(best)
