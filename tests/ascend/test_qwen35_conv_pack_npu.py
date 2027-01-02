# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compare the Dense QKV planes and single-frame record to private CANN windows."""

import pytest
import torch

from tests.helpers.npu import require_ascend_950

pytestmark = [pytest.mark.l2, pytest.mark.npu_test]


@pytest.mark.parametrize("width", [4, 20, 128])  # type: ignore[misc]
def test_dense_conv_planes_match_private_cann_windows(width: int) -> None:
    require_ascend_950()

    from cann_ops_transformer.ops import causal_conv1d_update

    from vllm_gr.platforms.npu.qwen35.conv_pack import direct_conv

    rng = torch.Generator().manual_seed(6144 + width)
    tail = torch.randn(1, 3, 6144, generator=rng).bfloat16()
    prompt = reference = record = tail.to("npu")
    weight = torch.randn(6144, 4, generator=rng).bfloat16().to("npu")
    # Siblings alternate between the two ends of the immutable D1 bank.
    maps = (torch.zeros(width, dtype=torch.long), (torch.arange(width) + 1) % 2 * (width - 1))
    for step, indices in enumerate(maps):
        parents = indices.to("npu")
        packed = torch.randn(width, 8192, generator=rng).bfloat16()
        # Preserve the stride of the model's combined QKVZ projection.
        mixed = packed.to("npu")[:, :6144]
        reference = reference.index_select(0, parents)
        expected = causal_conv1d_update(
            mixed.contiguous().view(width, 1, 6144),
            reference,
            weight.t().contiguous(),
            activation="silu",
            max_query_len=1,
            null_block_id=-1,
        )
        previous = record.cpu()
        out, raw = direct_conv(mixed, prompt, record, parents, weight, step)
        assert out.dtype == mixed.dtype and out.is_contiguous()
        qk = out[: width * 4096].view(width, 4096)
        v = out[width * 4096 :].view(width, 2048)
        actual = torch.cat((qk.cpu(), v.cpu()), dim=-1)
        target = expected.reshape(width, 6144).cpu()
        assert torch.equal(actual.view(torch.int16), target.view(torch.int16))
        assert torch.equal(mixed.cpu(), packed[:, :6144])
        assert torch.equal(record.cpu(), previous)
        if step == 0:
            assert raw is not None and raw.is_contiguous() and raw.shape == (width, 6144)
            assert raw.untyped_storage().nbytes() == raw.nbytes
            assert torch.equal(raw.cpu(), packed[:, :6144])
            record = raw
        else:
            assert raw is None
    assert torch.equal(prompt.cpu(), tail)
