# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Exercise the native paged prefix and private KV reorder on an MLU."""

from __future__ import annotations

import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch

pytestmark = [pytest.mark.mlu_test, pytest.mark.l2]

_WIDTH = 4
_BLOCK_SIZE = 16
_QUERY_HEADS = 16
_KV_HEADS = 8
_HEAD_SIZE = 128
_SCALE = _HEAD_SIZE**-0.5


def _dense_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    group_size = _QUERY_HEADS // _KV_HEADS
    key = key.float().repeat_interleave(group_size, dim=2)
    value = value.float().repeat_interleave(group_size, dim=2)
    scores = torch.einsum("rhd,rshd->rhs", query.float(), key) * _SCALE
    return torch.einsum("rhs,rshd->rhd", scores.softmax(dim=-1), value)


@unittest.skipUnless(find_spec("vllm_mlu") is not None, "requires the Cambricon vLLM runtime")
class TestMLUBeamAttention(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        try:
            import torch_mlu  # noqa: F401
        except ImportError as exc:
            raise unittest.SkipTest(f"torch_mlu unavailable: {exc}") from exc
        if not torch.mlu.is_available():
            raise unittest.SkipTest("no MLU device is visible")

    def test_decode_and_reorder_keep_shared_prefix_intact(self) -> None:
        with torch.inference_mode():
            for prompt_length in (15, 16, 19):
                with self.subTest(prompt_length=prompt_length):
                    self._check_two_decode_stages(prompt_length)

    def test_single_paged_decode_owns_tail_across_reorder_and_reuse(self) -> None:
        with torch.inference_mode():
            for prompt_length in (15, 16, 17):
                with self.subTest(prompt_length=prompt_length):
                    self._check_two_decode_stages(prompt_length, paged=True)

    def test_split_workspace_uses_one_copy_of_wide_beam_prompt_pages(self) -> None:
        with torch.inference_mode():
            for width in (32, 128):
                with self.subTest(width=width):
                    self._check_two_decode_stages(1024, width=width)

    def _check_two_decode_stages(
        self, prompt_length: int, *, paged: bool = False, width: int = _WIDTH
    ) -> None:
        from vllm_mlu import _mlu_ops, mlu_config

        from vllm_gr.v1.attention.backends.beam_attn_mlu import (
            MLUBeamAttentionBackend,
            MLUBeamKVPool,
            MLUPagedBeamKVPool,
        )

        device = torch.device("mlu", torch.mlu.current_device())
        with patch.object(mlu_config, "_MLU_CONFIG", mlu_config.MluConfig()):
            impl = MLUBeamAttentionBackend.get_impl_cls()(
                num_heads=_QUERY_HEADS,
                head_size=_HEAD_SIZE,
                scale=_SCALE,
                num_kv_heads=_KV_HEADS,
                alibi_slopes=None,
                sliding_window=None,
                kv_cache_dtype="auto",
            )
        n_blocks = (prompt_length + _BLOCK_SIZE - 1) // _BLOCK_SIZE
        cache = torch.full(
            (n_blocks + 1, _KV_HEADS, _BLOCK_SIZE, 2 * _HEAD_SIZE),
            11,
            device=device,
            dtype=torch.bfloat16,
        )
        name = "model.layers.0.self_attn.attn"
        layer = SimpleNamespace(layer_name=name, impl=impl, kv_cache=cache)
        paged_key, paged_value = impl.get_beam_prefix_cache(layer)
        generator = torch.Generator().manual_seed(113 + prompt_length)

        def values(*shape: int) -> torch.Tensor:
            return torch.randn(shape, generator=generator).to(torch.bfloat16)

        prefix_key = values(prompt_length, _KV_HEADS, _HEAD_SIZE)
        prefix_value = values(prompt_length, _KV_HEADS, _HEAD_SIZE)

        def store_prompt(physical_blocks: list[int]) -> torch.Tensor:
            for prompt_block, physical_block in enumerate(physical_blocks):
                start = prompt_block * _BLOCK_SIZE
                stop = min(start + _BLOCK_SIZE, prompt_length)
                paged_key[physical_block, :, : stop - start].copy_(
                    prefix_key[start:stop].transpose(0, 1).to(device)
                )
                paged_value[physical_block, :, : stop - start].copy_(
                    prefix_value[start:stop].transpose(0, 1).to(device)
                )
            # Extra block capacity must be ignored when building the prompt table.
            return torch.tensor([*physical_blocks, -1], device=device, dtype=torch.int32)

        pages = store_prompt(list(range(n_blocks - 1, -1, -1)))
        before = cache.clone()
        if paged:
            pool = MLUPagedBeamKVPool({name: layer}, _WIDTH, max_prompt_length=20)
            pool.prepare_prompt(pages, prompt_length)
        else:
            pool = MLUBeamKVPool({name: layer}, width, max_prompt_length=prompt_length)
        stage_one_key = values(width, _KV_HEADS, _HEAD_SIZE)
        stage_one_value = values(width, _KV_HEADS, _HEAD_SIZE)
        stage_two_key = values(width, _KV_HEADS, _HEAD_SIZE)
        stage_two_value = values(width, _KV_HEADS, _HEAD_SIZE)
        groups = width // _WIDTH
        parent_ids = torch.arange(0, width, _WIDTH, dtype=torch.int32).repeat_interleave(_WIDTH)
        parent_ids += torch.tensor([1, 0, 1, -7], dtype=torch.int32).repeat(groups)
        active_one = torch.tensor([True, True, False, False]).repeat(groups)
        active_two = torch.tensor([True, True, True, False]).repeat(groups)
        oracle_rows = (
            torch.arange(width)
            if groups == 1
            else torch.tensor([0, 1, 2, 3, width - 4, width - 3, width - 2, width - 1])
        )

        def check_stage(
            key: torch.Tensor,
            value: torch.Tensor,
            active: torch.Tensor,
            expected_key: torch.Tensor,
            expected_value: torch.Tensor,
        ) -> None:
            query = values(width, _QUERY_HEADS, _HEAD_SIZE)
            q, k, v = [tensor.to(device) for tensor in (query, key, value)]
            output = torch.empty_like(q)
            lengths = expected_key.shape[1]
            device_active = active.to(device)
            forbidden = AssertionError("MLU attention copied or synchronized a device tensor")
            with (
                patch.object(torch.Tensor, "cpu", side_effect=forbidden),
                patch.object(torch.Tensor, "item", side_effect=forbidden),
                patch.object(torch.Tensor, "__bool__", side_effect=forbidden),
                pool.decode(pages, prompt_length, device_active, lengths),
                patch.object(
                    _mlu_ops, "flash_attention", wraps=_mlu_ops.flash_attention
                ) as flash_attention,
            ):
                impl.forward(layer, q, k, v, cache, None, output)
            rows = oracle_rows.numel()
            dense_key = torch.cat(
                (prefix_key.expand(rows, -1, -1, -1), expected_key[oracle_rows]), dim=1
            )
            dense_value = torch.cat(
                (prefix_value.expand(rows, -1, -1, -1), expected_value[oracle_rows]), dim=1
            )
            self.assertEqual(
                [call.kwargs["return_lse"] for call in flash_attention.call_args_list],
                [False],
            )
            if paged or groups == 1:
                self._assert_paged_call(
                    flash_attention.call_args.kwargs, prompt_length, active, dense_key, dense_value
                )
            else:
                tables = flash_attention.call_args.kwargs["block_tables"].cpu()
                complete_pages = prompt_length // _BLOCK_SIZE
                torch.testing.assert_close(
                    tables[:, :complete_pages], tables[:1, :complete_pages].expand(width, -1)
                )
                assert tables[:, complete_pages:].unique().numel() == width
            expected = _dense_attention(query[oracle_rows], dense_key, dense_value)
            expected[~active[oracle_rows]] = 0
            torch.testing.assert_close(
                output.cpu()[oracle_rows].float(), expected, atol=0.02, rtol=0
            )

        check_stage(
            stage_one_key,
            stage_one_value,
            active_one,
            stage_one_key[:, None],
            stage_one_value[:, None],
        )
        pool.reorder(parent_ids.to(device), active_two.to(device))
        safe_parents = torch.where(active_two, parent_ids, 0)
        check_stage(
            stage_two_key,
            stage_two_value,
            active_two,
            torch.stack((stage_one_key.index_select(0, safe_parents), stage_two_key), dim=1),
            torch.stack((stage_one_value.index_select(0, safe_parents), stage_two_value), dim=1),
        )
        pool.reset()
        torch.testing.assert_close(cache.cpu(), before.cpu(), atol=0, rtol=0)

        if paged:
            # A new owner with the same shape may receive different native pages.
            # Keep the workspace allocation and force fresh mirrored KV contents.
            prefix_key = values(prompt_length, _KV_HEADS, _HEAD_SIZE)
            prefix_value = values(prompt_length, _KV_HEADS, _HEAD_SIZE)
            pages = store_prompt(list(range(1, n_blocks + 1)))
            before = cache.clone()
            pool.prepare_prompt(pages, prompt_length)
            check_stage(
                stage_one_key,
                stage_one_value,
                active_one,
                stage_one_key[:, None],
                stage_one_value[:, None],
            )
            pool.reset()
            torch.testing.assert_close(cache.cpu(), before.cpu(), atol=0, rtol=0)
            pool.prepare_prompt(pages, prompt_length)

        with (
            self.assertRaisesRegex(RuntimeError, "simulated forward failure"),
            pool.decode(pages, prompt_length, active_one.to(device), 1),
        ):
            raise RuntimeError("simulated forward failure")
        # Outside the eager decode scope, retain native profiling and prefill routing.
        query = values(_WIDTH, _QUERY_HEADS, _HEAD_SIZE).to(device)
        output = torch.ones_like(query)
        impl.forward(layer, query, None, None, cache, None, output)
        torch.testing.assert_close(output.cpu(), torch.zeros_like(output, device="cpu"))

    def _assert_paged_call(
        self,
        args: dict[str, Any],
        prompt_length: int,
        active: torch.Tensor,
        expected_key: torch.Tensor,
        expected_value: torch.Tensor,
    ) -> None:
        length = expected_key.shape[1]
        complete_prompt_pages = prompt_length // _BLOCK_SIZE
        used_pages = (length + _BLOCK_SIZE - 1) // _BLOCK_SIZE
        row_pages = args["block_tables"].cpu()[:, :used_pages]
        self.assertEqual(tuple(row_pages.shape), (_WIDTH, used_pages))
        self.assertEqual(args["max_seq_len_kv"], length)
        shared_pages = row_pages[0, :complete_prompt_pages]
        torch.testing.assert_close(
            row_pages[:, :complete_prompt_pages], shared_pages.expand(_WIDTH, -1)
        )
        private_pages = row_pages[active, complete_prompt_pages:].flatten()
        self.assertEqual(private_pages.unique().numel(), private_pages.numel())
        self.assertFalse(set(private_pages.tolist()) & set(shared_pages.tolist()))

        for cache, expected in ((args["k"], expected_key), (args["v"], expected_value)):
            for row in active.nonzero().flatten().tolist():
                # TMO's block table addresses LBHNC pages in one KV workspace.
                ordered = cache.index_select(0, row_pages[row].to(cache.device, torch.long))
                tokens = ordered.transpose(1, 2).reshape(-1, _KV_HEADS, _HEAD_SIZE)[:length]
                torch.testing.assert_close(tokens.cpu(), expected[row], atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
