# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock

import pytest
import torch

from vllm_gr.platforms.musa.attention import reorder_suffix_kv

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("parent_ids", "active_mask", "step", "execute"),
    [
        ([1, 0, 1], [True, True, True], 1, True),
        ([2, -1, 0], [True, False, True], 3, True),
        ([-1, -1, -1], [True, True, True], 2, False),
    ],
)
def test_reorder_suffix_kv_preserves_source_history(
    parent_ids: list[int], active_mask: list[bool], step: int, execute: bool
) -> None:
    source = torch.arange(192, dtype=torch.float32).reshape(2, 3, 2, 4, 4)
    key = source.clone()
    value = source + 100
    expected = source.clone()

    reorder_suffix_kv(
        key,
        value,
        1,
        torch.tensor(parent_ids),
        torch.tensor(step),
        torch.tensor(active_mask),
        torch.tensor(execute),
    )

    for destination, parent in enumerate(parent_ids):
        if execute and active_mask[destination]:
            expected[1, destination, :, : step + 1] = source[1, parent, :, : step + 1]

    torch.testing.assert_close(key, expected, rtol=0, atol=0)
    torch.testing.assert_close(value, expected + 100, rtol=0, atol=0)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.parametrize("path", ["musa", "vec4", "scalar"])  # type: ignore[misc]
def test_runner_routes_kv_reorder_to_one_backend(
    path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm_gr.v1.worker.cuda import beam_search_runner as runners

    kernels = {
        name: MagicMock()
        for name in (
            "_select_kv_gather_kernel",
            "_select_kv_scatter_kernel",
            "_select_kv_gather_vec4_kernel",
            "_select_kv_scatter_vec4_kernel",
        )
    }
    for name, kernel in kernels.items():
        monkeypatch.setattr(runners, name, kernel)
    callback = Mock()
    runner: Any = object.__new__(runners.BeamSearchRunner)
    runner._musa_reorder_kv = callback if path == "musa" else None
    runner._kv_vec4_kwargs = {} if path == "vec4" else None
    runner._kv_kwargs = {}
    runner._kv_args = ()
    runner._kv_grid = (1,)
    pool = SimpleNamespace(unshared_key=torch.empty(1), unshared_value=torch.empty(1))
    runner.session = SimpleNamespace(slot=0, context=SimpleNamespace(pools=[pool]))
    runner._state = {
        "parent_ids": torch.tensor([0]),
        "num_decode_steps": torch.tensor([1]),
        "active_mask": torch.tensor([True]),
    }
    runner._scratch = {"reorder": torch.tensor([True])}

    runner._reorder_kv()

    assert callback.call_count == int(path == "musa")
    expected = {
        "musa": set(),
        "vec4": {"_select_kv_gather_vec4_kernel", "_select_kv_scatter_vec4_kernel"},
        "scalar": {"_select_kv_gather_kernel", "_select_kv_scatter_kernel"},
    }[path]
    assert {
        name for name, kernel in kernels.items() if kernel.call_count or kernel.mock_calls
    } == expected
