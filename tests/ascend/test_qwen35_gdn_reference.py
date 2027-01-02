# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check how the GDN oracle maps query and key heads onto value heads."""

import pytest
import torch

from tests.ascend import qwen35_gdn_reference as ref

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


@pytest.mark.parametrize(("keys", "values"), [(16, 16), (4, 8), (3, 8)])  # type: ignore[misc]
def test_gdn_reference_heads(keys: int, values: int) -> None:
    # With zero initial state and a unit update gate, the answer is v (k dot q) / sqrt(d).
    rng = torch.Generator().manual_seed(82)
    q, k = (torch.randn(1, keys, 8, generator=rng) for _ in range(2))
    v = torch.randn(1, values, 8, generator=rng)
    args = q, k, v, torch.zeros(1, values), torch.ones(1, values), torch.zeros(1, values, 8, 8)
    for run in (ref.chunk, ref.recurrent):
        if values % keys:
            with pytest.raises(ValueError, match="head count"):
                run(*args)
            continue
        heads = torch.arange(values) * keys // values
        output, state = run(*args)
        expected = v.unsqueeze(-1) * k[:, heads].unsqueeze(-2)
        torch.testing.assert_close(state, expected)
        torch.testing.assert_close(output, (expected * q[:, heads, None]).sum(-1) * 8**-0.5)
