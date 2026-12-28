# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compare the single-sort device path against the stock selector."""

import os
from unittest.mock import Mock

import pytest
import torch

from tests.ascend.test_compact_trie import _layout
from vllm_gr.constraints.backend import HostRoots, SelectionRequest
from vllm_gr.platforms.npu.gr.beam import constraints as candidates

pytestmark = [pytest.mark.l2, pytest.mark.npu_test]


@pytest.mark.parametrize("depth", [3, 4])  # type: ignore[misc]
@pytest.mark.parametrize("k", [1, 4, 32])  # type: ignore[misc]
def test_narrow_trie(monkeypatch: pytest.MonkeyPatch, depth: int, k: int) -> None:
    interpreted = os.getenv("TRITON_INTERPRET") == "1"
    if not interpreted:
        pytest.importorskip("torch_npu")
        if not torch.npu.is_available():
            pytest.skip("Requires Ascend")
    pytest.importorskip("triton")
    from vllm_gr.platforms.npu.gr.beam import narrow_trie

    if interpreted:
        # The interpreter executes on CPU. Keep the real dispatch guard on NPU.
        monkeypatch.setattr(candidates, "_supports_narrow_trie", lambda *_: True)
    device = torch.device("cpu" if interpreted else "npu:0")
    prefix = (7, 9) if depth == 3 else (7, 9, 12)
    paths = [(0, *prefix, t) for t in (0, 4, 777)] + [(0, 8, *prefix[1:], 10)]
    backend = candidates.AscendConstraintBackend(
        _layout(paths, 1024), device=device, max_top_k=k, max_rows=5
    )
    try:
        backend.prepare_stage_vocab(True)
        vocab = backend.stage_vocab
        assert vocab is not None
        select = Mock(wraps=narrow_trie.select_narrow_trie)
        monkeypatch.setattr(narrow_trie, "select_narrow_trie", select)
        # All equal, invalid prefix, NaN, +/-inf, padded width, and a partial row tile.
        x = torch.ones((5, vocab.vocab_size), device=device)
        x[2, 0] = float("nan")
        x[3, 0] = float("inf")
        x[4, :] = -float("inf")
        ids = torch.zeros((5, depth), device=device, dtype=torch.int32)
        ids[:, :-1] = torch.tensor(
            [prefix, (6, *prefix[1:]), prefix, prefix, prefix], device=device, dtype=torch.int32
        )
        temps = torch.tensor([0.7, 1.0, 0.0, 0.3, 1.0], device=device)
        for step in range(depth):
            request = SelectionRequest(ids, temps, step, k, HostRoots((0,) * 5))
            select.reset_mock()
            backend.enable_narrow_trie = False
            ref = backend.select_request(x, request)
            select.assert_not_called()
            backend.enable_narrow_trie = True
            result = backend.select_request(x, request)
            select.assert_called_once()
            assert torch.equal(result.token_ids, ref.token_ids)
            assert torch.equal(result.valid_mask, ref.valid_mask)
            torch.testing.assert_close(
                result.logprobs,
                ref.logprobs,
                atol=1e-6 if interpreted else 0,
                rtol=0,
                equal_nan=True,
            )
    finally:
        backend.close()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])  # type: ignore[misc]
def test_narrow_shared_window_parent_order(dtype: torch.dtype) -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Requires Ascend")
    device = torch.device("npu:0")
    paths: list[tuple[int, ...]] = [(0, 11, 7, 101), (0, 11, 7, 211), (0, 53, 137, 221)]
    backend = candidates.AscendConstraintBackend(
        _layout(paths, 512), device=device, max_top_k=2, max_rows=2, dtype=dtype
    )
    try:
        backend.enable_narrow_trie = True
        backend.prepare_stage_vocab(True)
        vocab = backend.stage_vocab
        assert vocab is not None and vocab.stage_token_ids[2].tolist() == [101, 211, 221]
        logits = torch.full((2, vocab.vocab_size), 1000.0, dtype=dtype, device=device)
        window = torch.tensor([[8.0, -20.0, 0.0], [8.0, 7.0, -20.0]])
        logits[:, :3] = window.to(device, dtype)
        prefixes = torch.tensor([[53, 137, 0], [11, 7, 0]], device=device, dtype=torch.int32)
        request = SelectionRequest(prefixes, torch.ones(1, device=device), 2, 2, HostRoots((0, 0)))
        output = backend.select_request(logits, request)
        assert output.token_ids[:, 0].tolist() == [221, 101]
        expected = window.log_softmax(1)[[0, 1], [2, 0]]
        torch.testing.assert_close(output.logprobs[:, 0].cpu(), expected, atol=2e-5, rtol=2e-5)
        assert output.logprobs[:, 0].argmax().item() == 1
    finally:
        backend.close()
