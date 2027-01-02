# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check packed KV and unaligned FIA Decode against logical token order."""

import pytest
import torch
import torch.nn.functional as F

from tests.helpers.npu import require_ascend_950

pytestmark = [pytest.mark.l2, pytest.mark.npu_test]


@pytest.mark.parametrize("length", [127, 128, 129, 256])  # type: ignore[misc]
def test_pack_gqa_kv_page_boundaries(length: int) -> None:
    require_ascend_950()

    from vllm_gr.platforms.npu.attention import BeamDecodeMetadata
    from vllm_gr.platforms.npu.qwen35.attention import beam_decode
    from vllm_gr.platforms.npu.qwen35.gqa_pack import pack_gqa_kv

    rng = torch.Generator().manual_seed(883)
    pages = torch.randn(2, 4, 128, 2, 256, generator=rng).bfloat16()
    cache = pages.to("npu")
    table = torch.tensor([[3]] if length <= 128 else [[3, 1]], dtype=torch.int32, device="npu")
    prompt = pages[:, [3, 1]].flatten(1, 2)[:, :length]
    # Logical order is [beam, step, K/V, head, dim]. Keep the projected row stride.
    tokens = torch.randn(128, 2, 2, 2, 256, generator=rng).bfloat16()
    expected_bank = torch.randn(2, 1, 128, 2, 2, 256, generator=rng).bfloat16()
    bank = expected_bank.to("npu")
    for step in range(2):
        key, value = tokens[:, step].contiguous().to("npu").unbind(1)
        if length == 128 and step == 0:
            repeated = key[:1].expand_as(key)
            assert pack_gqa_kv(cache, table, bank.unbind(0), repeated, value, length, step) is None
            assert torch.equal(bank.cpu(), expected_bank)
        result = pack_gqa_kv(cache, table, bank.unbind(0), key, value, length, step)
        if length % 128:
            assert result is None
            assert torch.equal(bank.cpu(), expected_bank)
            query = torch.randn(128, 8, 256, generator=rng).bfloat16()
            metadata = BeamDecodeMetadata(
                table,
                torch.tensor([length], dtype=torch.int32, device="npu"),
                {"attn": (bank[0], bank[1])},
                step,
                fixed_prefix=length,
            )
            out = beam_decode(query.to("npu"), key, value, cache, metadata, "attn", 256**-0.5)
            # Batch independent beams, with four query heads per KV head and no FIA mask.
            prefix = prompt[:, None].expand(-1, len(query), -1, -1, -1)
            history = tokens[:, : step + 1].movedim(2, 0)
            k, v = torch.cat((prefix, history), dim=2).transpose(2, 3).float()
            reference = F.scaled_dot_product_attention(query.float().unflatten(1, (2, 4)), k, v)
            torch.testing.assert_close(
                out.cpu().float(), reference.flatten(1, 2), atol=0.005, rtol=0.01
            )
        else:
            assert result is not None and len(result) == 2
            suffix = tokens[:, : step + 1].flatten(0, 1).transpose(0, 1)
            expected = torch.cat((prompt, suffix), dim=1).unsqueeze(1)
            torch.testing.assert_close(torch.stack(result).cpu(), expected, rtol=0, atol=0)
        expected_bank[:, 0, :, :, step] = tokens[:, step].transpose(0, 1)
        assert torch.equal(bank.cpu(), expected_bank)
    assert torch.equal(cache.cpu(), pages)
