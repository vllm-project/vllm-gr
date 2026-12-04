# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Exercise the native paged prefix and private KV reorder on an MLU."""

from __future__ import annotations

import unittest
from contextlib import nullcontext
from importlib.util import find_spec
from types import SimpleNamespace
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
    scores = torch.einsum("whd,wthd->wht", query.float(), key) * _SCALE
    return torch.einsum("wht,wthd->whd", scores.softmax(dim=-1), value)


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

    @torch.inference_mode()
    def test_decode_and_reorder_keep_shared_prefix_intact(self) -> None:
        for prompt_length in (15, 16, 19):
            with self.subTest(prompt_length=prompt_length):
                self._check_two_decode_stages(prompt_length)

    def test_short_wide_batch_preserves_native_dense_geometry(self) -> None:
        from vllm_gr.v1.worker.mlu.native_decode import MLUBatchedNativeBeamDecode

        scorer = MLUBatchedNativeBeamDecode.__new__(MLUBatchedNativeBeamDecode)
        scorer._max_length = scorer._packed_score_limit = 64
        scorer._packed = SimpleNamespace(copy_prompt=lambda *args: None, reset=lambda: None)
        runner = SimpleNamespace(
            model=lambda **kwargs: None,
            device=torch.device("cpu"),
            dtype=torch.float32,
            vocab_size=8,
        )
        prompts = (torch.zeros(25, dtype=torch.int32), torch.zeros(42, dtype=torch.int32))
        width = 32
        prefixes = torch.zeros((2, width, 1), dtype=torch.int32)
        mask = torch.ones(2 * width, dtype=torch.bool)

        def score_wave(
            _runner,
            _prefixes,
            _active,
            _lengths,
            groups,
            dense_tokens,
            *,
            prompt_slots,
            scorer=None,
        ):
            if scorer is not None:
                scorer.waves.append((groups, dense_tokens))
                return None
            rows = sum(stop - start for _, start, stop in groups)
            return torch.full((rows, runner.vocab_size), dense_tokens, dtype=runner.dtype)

        compact_result = object()
        projection = SimpleNamespace(waves=[], output=lambda: compact_result)
        with (
            patch.object(scorer, "_cold_prefill", side_effect=lambda *_: nullcontext(None)),
            patch.object(scorer, "_prefix_caches", return_value={}),
            patch.object(scorer, "_score_wave", side_effect=score_wave) as wave,
        ):
            scores = scorer.score_batch(runner, prompts, prefixes, mask, (width, width))
            compact = scorer.score_batch(
                runner, prompts, prefixes, mask, (width, width), scorer=projection
            )
            reordered_scores = scorer.score_batch(
                runner, prompts[::-1], prefixes, mask, (width, width)
            )

        self.assertIs(compact, compact_result)
        self.assertEqual(
            [call.args[-1] for call in wave.call_args_list], [26, 26, 43] * 2 + [43, 26, 26]
        )
        self.assertEqual(
            [call.kwargs["prompt_slots"] for call in wave.call_args_list],
            [[0, 1]] * 6 + [[1, 0]] * 3,
        )
        self.assertEqual(
            projection.waves,
            [(((0, 0, 26),), 26), (((0, 26, 32),), 26), (((1, 0, 32),), 43)],
        )
        torch.testing.assert_close(scores[:width], torch.full_like(scores[:width], 26))
        torch.testing.assert_close(scores[width:], torch.full_like(scores[width:], 43))
        torch.testing.assert_close(reordered_scores[:width], scores[width:])
        torch.testing.assert_close(reordered_scores[width:], scores[:width])

    @torch.inference_mode()
    def test_ragged_packed_suffix_matches_independent_native_attention(self) -> None:
        from vllm_mlu import _mlu_ops, mlu_config

        from vllm_gr.v1.attention.backends.beam_attn_mlu import (
            MLUBeamAttentionBackend,
            MLURaggedPackedBeamKVPool,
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
        impl.prefill_compute_dtype = torch.float32
        generator = torch.Generator().manual_seed(349)

        def values(*shape: int) -> torch.Tensor:
            return torch.randn(shape, generator=generator).to(device=device, dtype=torch.bfloat16)

        lengths = (17, 24, 33, 62)
        max_length = max(lengths)
        cache_pages = (max_length + _BLOCK_SIZE - 1) // _BLOCK_SIZE
        cache = values(cache_pages, _KV_HEADS, _BLOCK_SIZE, 2 * _HEAD_SIZE)
        name = "model.layers.0.self_attn.attn"
        layer = SimpleNamespace(layer_name=name, impl=impl, kv_cache=cache)
        pool = MLURaggedPackedBeamKVPool({name: layer}, _WIDTH, 4, max_prompt_length=max_length)
        spec = SimpleNamespace(block_size=_BLOCK_SIZE, page_size_bytes=cache[0].nbytes)
        self.assertEqual(
            pool.device_bytes, pool.estimate_device_bytes({name: spec}, _WIDTH, 4, max_length)
        )
        native = impl.get_beam_prefix_cache(layer)

        for count, depth in ((4, 2), (2, 1), (1, 2)):
            with self.subTest(batch_size=count, depth=depth):
                prompt_lengths = lengths[:count]
                prefixes = []
                for item, length in enumerate(prompt_lengths):
                    # ModelRunner uses the same cold-seed scratch for successive prompts.
                    cache.copy_(values(*cache.shape))
                    pool.copy_prompt(item, length, {name: native})
                    prefixes.append(
                        tuple(
                            part.transpose(1, 2).flatten(0, 1)[:length].clone() for part in native
                        )
                    )
                # Changing the scratch once more must not change any packed prompt.
                cache.zero_()
                rows = count * _WIDTH
                live_tokens = rows * depth
                physical_tokens = max(max(prompt_lengths) + depth, live_tokens) + 1
                q = values(physical_tokens, _QUERY_HEADS, _HEAD_SIZE)
                k, v = (values(physical_tokens, _KV_HEADS, _HEAD_SIZE) for _ in range(2))
                active = torch.arange(rows, device=device).remainder(_WIDTH).ne(3)
                actual = torch.empty_like(q)
                with (
                    pool.decode_suffix(prompt_lengths, depth, active),
                    patch.object(
                        _mlu_ops, "flash_attention", wraps=_mlu_ops.flash_attention
                    ) as flash,
                ):
                    impl.forward(layer, q, k, v, cache, None, actual)
                flash.assert_called_once()
                args = flash.call_args.kwargs
                self.assertEqual(args["q"].size(0), live_tokens)
                self.assertEqual(args["max_seq_len_q"], depth)
                self.assertEqual(args["max_seq_len_kv"], max(prompt_lengths) + depth)
                self.assertIsNone(args["block_tables"])
                expected = torch.zeros_like(q)
                for item, (length, pair) in enumerate(zip(prompt_lengths, prefixes, strict=True)):
                    with self.subTest(item=item):
                        size = length + depth
                        native_offsets = torch.tensor((0, size), dtype=torch.int32, device=device)
                        for beam_idx in range(_WIDTH - 1):
                            start = (item * _WIDTH + beam_idx) * depth
                            span = slice(start, start + depth)
                            native_q = torch.cat(
                                (values(length, _QUERY_HEADS, _HEAD_SIZE), q[span])
                            )
                            native_k = torch.cat((pair[0], k[span]))
                            native_v = torch.cat((pair[1], v[span]))
                            native_out = torch.empty_like(native_q)
                            _mlu_ops.flash_attention(
                                **{
                                    **args,
                                    "q": native_q,
                                    "k": native_k,
                                    "v": native_v,
                                    "out": native_out,
                                    "cu_seq_lens_q": native_offsets,
                                    "cu_seq_lens_kv": native_offsets,
                                    "max_seq_len_q": size,
                                    "max_seq_len_kv": size,
                                }
                            )
                            expected[span].copy_(native_out[-depth:])
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                pool.reset()

    @torch.inference_mode()
    def test_long_packed_wave_reuses_prompt_slots_in_requested_order(self) -> None:
        from vllm_mlu import _mlu_ops, mlu_config

        from vllm_gr.v1.attention.backends.beam_attn_mlu import (
            MLUBeamAttentionBackend,
            MLURaggedPackedBeamKVPool,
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
        impl.prefill_compute_dtype = torch.float32
        generator = torch.Generator().manual_seed(624)

        def values(*shape: int) -> torch.Tensor:
            return torch.randn(shape, generator=generator).to(device=device, dtype=torch.bfloat16)

        length, depth = 382, 2
        groups = ((2, 2), (0, 1), (3, 2))
        row_count = sum(count for _, count in groups)
        kv_length = length + depth
        pages = (length + _BLOCK_SIZE - 1) // _BLOCK_SIZE
        cache = values(pages, _KV_HEADS, _BLOCK_SIZE, 2 * _HEAD_SIZE)
        name = "model.layers.0.self_attn.attn"
        layer = SimpleNamespace(layer_name=name, impl=impl, kv_cache=cache)
        pool = MLURaggedPackedBeamKVPool(
            {name: layer},
            32,
            4,
            max_prompt_length=length,
            tile_tokens=2048,
            full_query_heads=_QUERY_HEADS,
        )
        spec = SimpleNamespace(
            block_size=_BLOCK_SIZE,
            page_size_bytes=cache[0].nbytes,
            head_size=_HEAD_SIZE,
            dtype=cache.dtype,
        )
        self.assertEqual(
            pool.device_bytes,
            pool.estimate_device_bytes(
                {name: spec}, 32, 4, length, tile_tokens=2048, full_query_heads=_QUERY_HEADS
            ),
        )
        prefixes = []
        native = impl.get_beam_prefix_cache(layer)
        for item in range(4):
            cache.copy_(values(*cache.shape))
            pool.copy_prompt(item, length, {name: native})
            prefixes.append(
                tuple(part.transpose(1, 2).flatten(0, 1)[:length].clone() for part in native)
            )
        live_tokens = row_count * depth
        q = values(live_tokens + 1, _QUERY_HEADS, _HEAD_SIZE)
        k, v = (values(live_tokens + 1, _KV_HEADS, _HEAD_SIZE) for _ in range(2))
        active = torch.ones(row_count, dtype=torch.bool, device=device)
        active[1] = False
        actual = torch.empty_like(q)
        with (
            pool.decode_wave(groups, depth, active, full_query=True),
            patch.object(_mlu_ops, "flash_attention", wraps=_mlu_ops.flash_attention) as flash,
        ):
            impl.forward(layer, q, k, v, cache, None, actual)
        flash.assert_called_once()
        args = flash.call_args.kwargs
        self.assertEqual(args["max_seq_len_q"], kv_length)
        self.assertEqual(args["q"].size(0), row_count * kv_length)
        rows = [item for item, count in groups for _ in range(count)]
        expected = torch.zeros_like(q)
        offsets = torch.tensor((0, kv_length), dtype=torch.int32, device=device)
        for index, item in enumerate(rows):
            span = slice(index * depth, (index + 1) * depth)
            native_q = torch.cat((values(length, _QUERY_HEADS, _HEAD_SIZE), q[span]))
            native_k = torch.cat((prefixes[item][0], k[span]))
            native_v = torch.cat((prefixes[item][1], v[span]))
            native_out = torch.empty_like(native_q)
            _mlu_ops.flash_attention(
                **{
                    **args,
                    "q": native_q,
                    "k": native_k,
                    "v": native_v,
                    "out": native_out,
                    "cu_seq_lens_q": offsets,
                    "cu_seq_lens_kv": offsets,
                }
            )
            expected[span].copy_(native_out[-depth:])
        expected[depth : 2 * depth].zero_()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        pool.reset()

    @torch.inference_mode()
    def test_single_paged_decode_owns_tail_across_reorder_and_reuse(self) -> None:
        for prompt_length in (15, 16, 17):
            with self.subTest(prompt_length=prompt_length):
                self._check_two_decode_stages(prompt_length, paged=True)

    @torch.inference_mode()
    def test_paged_suffix_batches_two_causal_queries_per_branch(self) -> None:
        from vllm_mlu import _mlu_ops, mlu_config

        from vllm_gr.v1.attention.backends.beam_attn_mlu import (
            MLUBeamAttentionBackend,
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
        impl.prefill_compute_dtype = torch.float32
        cache = torch.zeros(
            (2, _KV_HEADS, _BLOCK_SIZE, 2 * _HEAD_SIZE), device=device, dtype=torch.bfloat16
        )
        name = "model.layers.0.self_attn.attn"
        layer = SimpleNamespace(layer_name=name, impl=impl, kv_cache=cache)
        base_key, base_value = impl.get_beam_prefix_cache(layer)
        pool = MLUPagedBeamKVPool({name: layer}, _WIDTH, max_prompt_length=20, retain_suffix=False)
        gen = torch.Generator().manual_seed(201)

        def tokens(rows: int, heads: int) -> torch.Tensor:
            return torch.randn((rows, heads, _HEAD_SIZE), generator=gen).bfloat16()

        for prompt_length in (15, 16, 17):
            with self.subTest(prompt_length=prompt_length):
                prefix = [tokens(prompt_length, _KV_HEADS) for _ in range(2)]
                count = (prompt_length + _BLOCK_SIZE - 1) // _BLOCK_SIZE
                for base, entries in zip((base_key, base_value), prefix, strict=True):
                    for page, chunk in enumerate(entries.split(_BLOCK_SIZE)):
                        base[page, :, : chunk.size(0)].copy_(chunk.transpose(0, 1))
                original = cache.clone()
                pool.prepare_prompt(
                    torch.arange(count, dtype=torch.int32, device=device), prompt_length
                )
                depth = 2
                active_tokens = _WIDTH * depth
                q = tokens(active_tokens + 1, _QUERY_HEADS)
                k, v = [tokens(active_tokens + 1, _KV_HEADS) for _ in range(2)]
                qr, kr, vr = [tensor.to(device) for tensor in (q, k, v)]
                output = torch.empty_like(qr)
                with (
                    pool.decode_suffix(prompt_length, depth, _WIDTH),
                    patch.object(
                        _mlu_ops, "flash_attention", wraps=_mlu_ops.flash_attention
                    ) as flash,
                ):
                    impl.forward(layer, qr, kr, vr, cache, None, output)
                flash.assert_called_once()
                args = flash.call_args.kwargs
                self.assertIs(args["is_causal"], True)
                self.assertIs(args["return_lse"], False)
                self.assertEqual(args["cu_seq_lens_q"].tolist(), [0, 2, 4, 6, 8])
                dense_k, dense_v = (
                    torch.cat(
                        (
                            common.expand(_WIDTH, -1, -1, -1),
                            tail[:active_tokens].unflatten(0, (_WIDTH, depth)),
                        ),
                        dim=1,
                    )
                    for common, tail in zip(prefix, (k, v), strict=True)
                )
                self._assert_paged_call(
                    args, prompt_length, torch.ones(_WIDTH, dtype=torch.bool), dense_k, dense_v
                )
                expected = torch.stack(
                    [
                        _dense_attention(
                            q[offset:active_tokens:depth],
                            dense_k[:, : prompt_length + offset + 1],
                            dense_v[:, : prompt_length + offset + 1],
                        )
                        for offset in range(depth)
                    ],
                    dim=1,
                ).flatten(0, 1)
                torch.testing.assert_close(
                    output[:active_tokens].cpu().float(), expected, atol=0.02, rtol=0
                )
                torch.testing.assert_close(output[active_tokens:].cpu(), torch.zeros_like(q[-1:]))
                torch.testing.assert_close(cache, original, atol=0, rtol=0)
                pool.reset()

    @torch.inference_mode()
    def test_packed_suffix_matches_native_attention_and_reuses_one_layer_tile(self) -> None:
        from vllm_mlu import _mlu_ops, mlu_config

        from vllm_gr.v1.attention.backends.beam_attn_mlu import (
            MLUBeamAttentionBackend,
            MLUPackedBeamKVPool,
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
        impl.prefill_compute_dtype = torch.float32
        max_prompt_length, tile_tokens = 256, 2048
        cache_shape = (17, _KV_HEADS, _BLOCK_SIZE, 2 * _HEAD_SIZE)
        layers = {}
        source_caches = {}
        sources = {}
        for index in range(2):
            name = f"model.layers.{index}.self_attn.attn"
            cache = torch.full(cache_shape, 19, device=device, dtype=torch.bfloat16)
            layer = SimpleNamespace(layer_name=name, impl=impl, kv_cache=cache)
            layers[name] = layer
            sources[name] = torch.full_like(cache, -5)
            source_caches[name] = impl.get_beam_prefix_cache(layer, sources[name])

        pool = MLUPackedBeamKVPool(
            layers,
            max_prompt_length=max_prompt_length,
            tile_tokens=tile_tokens,
            full_query_heads=_QUERY_HEADS,
        )
        specs = {
            name: SimpleNamespace(
                block_size=_BLOCK_SIZE,
                page_size_bytes=layer.kv_cache[0].nbytes,
                head_size=_HEAD_SIZE,
                dtype=torch.bfloat16,
            )
            for name, layer in layers.items()
        }
        self.assertEqual(
            pool.device_bytes,
            pool.estimate_device_bytes(specs, max_prompt_length, tile_tokens, _QUERY_HEADS),
        )
        generator = torch.Generator().manual_seed(206)

        def tokens(rows: int, heads: int) -> torch.Tensor:
            return torch.randn((rows, heads, _HEAD_SIZE), generator=generator).bfloat16()

        for prompt_length, depth in ((15, 2), (16, 1), (81, 2), (158, 2), (190, 2), (253, 1)):
            with self.subTest(prompt_length=prompt_length, depth=depth):
                kv_length = prompt_length + depth
                full_query = kv_length >= 192
                requests = 8 if full_query else _WIDTH
                query_length = kv_length if full_query else depth
                count = (prompt_length + _BLOCK_SIZE - 1) // _BLOCK_SIZE
                pages = list(range(count, 0, -1))
                host_prefixes = {}
                for name, pair in source_caches.items():
                    prefix = tuple(tokens(prompt_length, _KV_HEADS) for _ in range(2))
                    host_prefixes[name] = prefix
                    for source, entries in zip(pair, prefix, strict=True):
                        for physical, chunk in zip(pages, entries.split(_BLOCK_SIZE), strict=True):
                            source[physical, :, : chunk.size(0)].copy_(chunk.transpose(0, 1))
                original = {name: source.clone() for name, source in sources.items()}
                pool.prepare_prompt(
                    torch.tensor([*pages, -1], dtype=torch.int32, device=device),
                    prompt_length,
                    source_caches=source_caches,
                )
                active_tokens = requests * depth
                with self.assertRaisesRegex(ValueError, "Invalid MLU packed suffix geometry"):
                    pool.decode_suffix(prompt_length, depth, tile_tokens // kv_length + 1)
                addresses = []
                outputs = []
                with pool.decode_suffix(prompt_length, depth, requests, full_query=full_query):
                    for name, layer in layers.items():
                        q = tokens(active_tokens + 1, _QUERY_HEADS)
                        k, v = [tokens(active_tokens + 1, _KV_HEADS) for _ in range(2)]
                        qr, kr, vr = [tensor.to(device) for tensor in (q, k, v)]
                        output = torch.full_like(qr, float("nan"))
                        with patch.object(
                            _mlu_ops, "flash_attention", wraps=_mlu_ops.flash_attention
                        ) as flash:
                            impl.forward(layer, qr, kr, vr, layer.kv_cache, None, output)
                        flash.assert_called_once()
                        args = flash.call_args.kwargs
                        self.assertIsNone(args["block_tables"])
                        self.assertIs(args["is_causal"], True)
                        self.assertIs(args["return_lse"], False)
                        self.assertEqual(args["max_seq_len_q"], query_length)
                        self.assertEqual(args["max_seq_len_kv"], kv_length)
                        self.assertEqual(args["compute_dtype"], torch.float32)
                        self.assertEqual(
                            args["cu_seq_lens_q"].tolist(),
                            [i * query_length for i in range(requests + 1)],
                        )
                        self.assertEqual(
                            args["cu_seq_lens_kv"].tolist(),
                            [i * kv_length for i in range(requests + 1)],
                        )
                        addresses.append((args["k"].data_ptr(), args["v"].data_ptr()))
                        dense_k, dense_v = (
                            torch.cat(
                                (
                                    prefix.expand(requests, -1, -1, -1),
                                    tail[:active_tokens].unflatten(0, (requests, depth)),
                                ),
                                dim=1,
                            )
                            for prefix, tail in zip(host_prefixes[name], (k, v), strict=True)
                        )
                        native_k = dense_k.flatten(0, 1).to(device)
                        native_v = dense_v.flatten(0, 1).to(device)
                        native_q = qr[:active_tokens].contiguous()
                        torch.testing.assert_close(args["k"], native_k, atol=0, rtol=0)
                        torch.testing.assert_close(args["v"], native_v, atol=0, rtol=0)
                        if full_query:
                            padded_q = args["q"].unflatten(0, (requests, kv_length))
                            torch.testing.assert_close(
                                padded_q[:, :-depth], torch.zeros_like(padded_q[:, :-depth])
                            )
                            torch.testing.assert_close(
                                padded_q[:, -depth:].flatten(0, 1), native_q, atol=0, rtol=0
                            )
                            single_q = tokens(requests * kv_length, _QUERY_HEADS).to(device)
                            single_q = single_q.unflatten(0, (requests, kv_length))
                            single_q[:, -depth:].copy_(native_q.unflatten(0, (requests, depth)))
                            native_out = torch.empty_like(single_q)
                            offsets = args["cu_seq_lens_kv"][:2]
                            for index in range(requests):
                                span = slice(index * kv_length, (index + 1) * kv_length)
                                _mlu_ops.flash_attention(
                                    **{
                                        **args,
                                        "q": single_q[index],
                                        "k": native_k[span],
                                        "v": native_v[span],
                                        "out": native_out[index],
                                        "cu_seq_lens_q": offsets,
                                        "cu_seq_lens_kv": offsets,
                                    }
                                )
                            expected = native_out[:, -depth:].flatten(0, 1)
                        else:
                            torch.testing.assert_close(args["q"], native_q, atol=0, rtol=0)
                            expected = torch.empty_like(native_q)
                            _mlu_ops.flash_attention(
                                **{
                                    **args,
                                    "q": native_q,
                                    "k": native_k,
                                    "v": native_v,
                                    "out": expected,
                                }
                            )
                        dense = torch.stack(
                            [
                                _dense_attention(
                                    q[offset:active_tokens:depth],
                                    dense_k[:, : prompt_length + offset + 1],
                                    dense_v[:, : prompt_length + offset + 1],
                                )
                                for offset in range(depth)
                            ],
                            dim=1,
                        ).flatten(0, 1)
                        outputs.append((output, expected, dense))
                self.assertEqual(addresses[0], addresses[1])
                for output, expected, dense in outputs:
                    torch.testing.assert_close(output[:active_tokens], expected, atol=0, rtol=0)
                    torch.testing.assert_close(
                        output[:active_tokens].cpu().float(), dense, atol=0.02, rtol=0
                    )
                    torch.testing.assert_close(
                        output[active_tokens:], torch.zeros_like(output[active_tokens:])
                    )
                for name, source in sources.items():
                    torch.testing.assert_close(source, original[name], atol=0, rtol=0)
                    torch.testing.assert_close(
                        layers[name].kv_cache, torch.full_like(layers[name].kv_cache, 19)
                    )
                pool.reset()

    def _check_two_decode_stages(self, prompt_length: int, *, paged: bool = False) -> None:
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
            pool = MLUBeamKVPool({name: layer}, _WIDTH)
        stage_one_key = values(_WIDTH, _KV_HEADS, _HEAD_SIZE)
        stage_one_value = values(_WIDTH, _KV_HEADS, _HEAD_SIZE)
        stage_two_key = values(_WIDTH, _KV_HEADS, _HEAD_SIZE)
        stage_two_value = values(_WIDTH, _KV_HEADS, _HEAD_SIZE)
        parent_ids = torch.tensor([1, 0, 1, -7], dtype=torch.int32)
        active_one = torch.tensor([True, True, False, False])
        active_two = torch.tensor([True, True, True, False])

        def check_stage(
            key: torch.Tensor,
            value: torch.Tensor,
            active: torch.Tensor,
            expected_key: torch.Tensor,
            expected_value: torch.Tensor,
        ) -> None:
            query = values(_WIDTH, _QUERY_HEADS, _HEAD_SIZE)
            q, k, v = [tensor.to(device) for tensor in (query, key, value)]
            output = torch.empty_like(q)
            lengths = expected_key.shape[1]
            device_active = active.to(device)
            forbidden = AssertionError("MLU attention copied or synchronized a device tensor")
            flash_context = (
                patch.object(_mlu_ops, "flash_attention", wraps=_mlu_ops.flash_attention)
                if paged
                else nullcontext()
            )
            with (
                patch.object(torch.Tensor, "cpu", side_effect=forbidden),
                patch.object(torch.Tensor, "item", side_effect=forbidden),
                patch.object(torch.Tensor, "__bool__", side_effect=forbidden),
                pool.decode(pages, prompt_length, device_active, lengths),
                flash_context as flash_attention,
            ):
                impl.forward(layer, q, k, v, cache, None, output)
            dense_key = torch.cat((prefix_key.expand(_WIDTH, -1, -1, -1), expected_key), dim=1)
            dense_value = torch.cat(
                (prefix_value.expand(_WIDTH, -1, -1, -1), expected_value), dim=1
            )
            if paged:
                assert flash_attention is not None
                flash_attention.assert_called_once()
                self._assert_paged_call(
                    flash_attention.call_args.kwargs, prompt_length, active, dense_key, dense_value
                )
            expected = _dense_attention(query, dense_key, dense_value)
            expected[~active] = 0
            torch.testing.assert_close(output.cpu().float(), expected, atol=0.02, rtol=0)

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

    def _assert_paged_call(self, args, prompt_length, active, expected_key, expected_value) -> None:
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
