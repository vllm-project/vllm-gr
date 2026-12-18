# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Real Ascend beam advance against the existing CPU rank/history oracle."""

from __future__ import annotations

from typing import Any

import pytest

pytestmark = [pytest.mark.l2, pytest.mark.npu_test]


@pytest.mark.parametrize(  # type: ignore[misc]
    ("dtype_name", "widths", "candidate_widths"),
    [
        ("float32", (32, 32, 32), (32, 32, 32)),
        ("bfloat16", (16, 32, 16), (32, 32, 32)),
        ("float16", (3, 5, 2), (5, 3, 4)),
    ],
)
def test_npu_advance_beams_matches_cpu(
    dtype_name: str, widths: tuple[int, ...], candidate_widths: tuple[int, ...]
) -> None:
    pytest.importorskip("torch_npu")
    import torch

    if not torch.npu.is_available():
        pytest.skip("No usable Ascend NPU")
    from vllm_gr.platforms.npu.backend.beam.state import advance_beams
    from vllm_gr.platforms.npu.backend.ops.triton.beam_kernel import (
        BeamAdvanceWorkspace,
    )

    device = torch.device("npu:0")
    dtype = getattr(torch, dtype_name)
    batch = 2
    workspace = BeamAdvanceWorkspace(batch, max(widths), max(candidate_widths), len(widths), device)
    cpu_state: Any = None
    npu_state: Any = None
    for step, (width, k) in enumerate(zip(widths, candidate_widths, strict=True)):
        rows = batch * (1 if cpu_state is None else cpu_state.width)
        # Deliberately include a non-contiguous input, exact rank ties,
        # masked/NaN/Inf candidates and one entirely invalid request.
        ids = torch.arange(rows * k, dtype=torch.int32).reshape(k, rows).T + step * 100
        scores = -(ids.remainder(7).float()) * 0.25
        mask = ids.remainder(11) != 0
        if step == 0 and dtype_name == "float16":
            mask[0].fill_(False)
        if step > 0:
            scores[0, 0] = torch.nan
            scores[-1, -1] = torch.inf
            scores[-1, 0] = -torch.inf
        scores = scores.to(dtype)
        cpu_state, cpu_parents = advance_beams(
            cpu_state, ids, scores, mask, batch_size=batch, output_width=width
        )
        npu_state, npu_parents = advance_beams(
            npu_state,
            ids.to(device),
            scores.to(device),
            mask.to(device),
            batch_size=batch,
            output_width=width,
            workspace=workspace,
        )
        for field in ("sequences", "scores", "parent_history", "valid_mask"):
            torch.testing.assert_close(
                getattr(npu_state, field).cpu(), getattr(cpu_state, field), rtol=0, atol=0
            )
        torch.testing.assert_close(npu_parents.cpu(), cpu_parents, rtol=0, atol=0)


@pytest.mark.parametrize("widths", [(128, 64, 128), (128, 128, 128)])  # type: ignore[misc]
def test_beam_workspace_reuses_two_state_banks_across_batches_and_widths(
    widths: tuple[int, ...],
) -> None:
    pytest.importorskip("torch_npu")
    import torch

    if not torch.npu.is_available():
        pytest.skip("No usable Ascend NPU")
    from vllm_gr.platforms.npu.backend.beam.state import advance_beams
    from vllm_gr.platforms.npu.backend.ops.triton.beam_kernel import (
        BeamAdvanceWorkspace,
    )

    device = torch.device("npu:0")
    workspace = BeamAdvanceWorkspace(4, 128, 128, 3, device)
    bank_pointers = tuple(buffer.data_ptr() for buffer in workspace.sequence_banks)
    scratch_pointer = workspace.cumulative.data_ptr()
    for batch in (1, 2, 4):
        host_state: Any = None
        state: Any = None
        for step, width in enumerate(widths):
            input_width = 1 if host_state is None else host_state.width
            rows = batch * input_width
            ids = torch.arange(rows * 128, dtype=torch.int32).reshape(rows, 128) + step * 100
            scores = -(ids.remainder(7).float()) * 0.25
            mask = ids.remainder(11) != 0
            previous = state
            snapshot = None if previous is None else previous.sequences.clone()
            host_state, host_parents = advance_beams(
                host_state, ids, scores, mask, batch_size=batch, output_width=width
            )
            state, parents = advance_beams(
                state,
                ids.to(device),
                scores.to(device),
                mask.to(device),
                batch_size=batch,
                output_width=width,
                workspace=workspace,
            )
            assert state.sequences.data_ptr() == bank_pointers[step % 2]
            assert workspace.cumulative.data_ptr() == scratch_pointer
            if previous is not None:
                torch.testing.assert_close(previous.sequences, snapshot, rtol=0, atol=0)
            for field in ("sequences", "scores", "parent_history", "valid_mask"):
                torch.testing.assert_close(
                    getattr(state, field).cpu(), getattr(host_state, field), rtol=0, atol=0
                )
            torch.testing.assert_close(parents.cpu(), host_parents, rtol=0, atol=0)
