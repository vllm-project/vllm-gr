# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Real OneRec-1.7B eager and native Prefix Cache qualification on Ascend A2."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

pytestmark = [pytest.mark.l2, pytest.mark.npu_test, pytest.mark.model_test]


def test_onerec_prefix_cache_and_explicit_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    model_path = os.environ.get("ONEREC_MODEL")
    if not model_path or not Path(model_path).is_dir():
        pytest.skip("Set ONEREC_MODEL to a local OneRec-1.7B checkpoint")
    monkeypatch.setenv("VLLM_PLUGINS", "vllm_gr_ascend")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    pytest.importorskip("torch_npu")
    import torch

    if not torch.npu.is_available():
        pytest.skip("No usable Ascend NPU")

    from vllm.engine.arg_utils import EngineArgs
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256_cbor
    from vllm.utils.network_utils import get_distributed_init_method, get_open_port
    from vllm.v1.attention.backends.utils import resolve_kv_cache_layout
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_planning import (
        get_kv_cache_config_from_groups,
        get_kv_cache_groups,
    )
    from vllm.v1.core.kv_cache_utils import (
        get_request_block_hasher,
        init_none_hash,
        resolve_cache_hit_alignment_tokens,
        resolve_kv_cache_block_sizes,
    )
    from vllm.v1.core.sched.output import (
        CachedRequestData,
        NewRequestData,
        SchedulerOutput,
    )
    from vllm.v1.request import Request

    from vllm_gr.platforms.npu.backend.attention.metadata import AscendAttentionMetadata
    from vllm_gr.platforms.npu.backend.worker.worker import AscendWorker

    config = EngineArgs(
        model=model_path,
        skip_tokenizer_init=True,
        dtype="bfloat16",
        enforce_eager=True,
        max_model_len=512,
        max_num_batched_tokens=512,
        max_num_seqs=2,
        enable_chunked_prefill=False,
        enable_prefix_caching=True,
        block_size=128,
        prefix_caching_hash_algo="sha256_cbor",
        gpu_memory_utilization=0.5,
    ).create_engine_config()
    hf = config.model_config.hf_config
    assert (
        hf.model_type,
        hf.num_hidden_layers,
        hf.num_attention_heads,
        hf.num_key_value_heads,
        hf.head_dim,
        hf.vocab_size,
    ) == (
        "qwen3",
        28,
        16,
        8,
        128,
        176384,
    )
    worker = AscendWorker(
        config, 0, 0, get_distributed_init_method("127.0.0.1", get_open_port()), True
    )
    try:
        worker.init_device()
        worker.load_model()
        layers = worker.get_kv_cache_layer_configs()
        assert len(layers) == 28
        assert all(layer.spec.page_size_bytes == 2 * 128 * 8 * 128 * 2 for layer in layers.values())
        layout = resolve_kv_cache_layout(
            config, [worker.get_supported_kv_cache_layouts()], layers.values()
        )
        assert layout.name == "LBNHC"
        worker.set_kv_cache_layout(layout.name, config.parallel_config.cp_kv_cache_interleave_size)
        memory = worker.determine_available_memory()
        groups = get_kv_cache_groups(config, layers)
        page_bytes = sum(layer.spec.page_size_bytes for layer in layers.values())
        num_blocks = min(16, memory // page_bytes)
        assert num_blocks > 0
        kv = get_kv_cache_config_from_groups(config, groups, num_blocks=num_blocks)
        assert kv.num_blocks == num_blocks
        kv.kv_cache_layout = config.cache_config.kv_cache_layout
        block_size, hash_size = resolve_kv_cache_block_sizes(kv, config)
        kv.hash_block_size = hash_size
        kv.cache_hit_alignment_tokens = resolve_cache_hit_alignment_tokens(
            kv, config, block_size, hash_size
        )
        worker.initialize_from_config(kv)
        runner = worker.model_runner
        layer_caches = runner.kv_cache.caches
        assert layer_caches.keys() == layers.keys()
        assert sum(cache.nbytes for cache in layer_caches.values()) == num_blocks * page_bytes
        assert block_size == 128
        assert config.cache_config.hash_block_size == hash_size
        assert config.cache_config.cache_hit_alignment_tokens == kv.cache_hit_alignment_tokens
        prefix_snapshot: dict[str, tuple[torch.Tensor, ...]] = {}
        init_none_hash(sha256_cbor)
        hasher = get_request_block_hasher(hash_size, sha256_cbor)

        def manager(enable_caching: bool) -> Any:
            return KVCacheManager(
                kv,
                config.model_config.max_model_len,
                block_size,
                hash_size,
                enable_caching=enable_caching,
            )

        def execute(mgr: Any, frame: Any, decode_ids: dict[str, int]) -> Any:
            frame.new_block_ids_to_zero = mgr.take_new_block_ids() or None
            copies, retained = mgr.take_kv_cache_block_copies()
            frame.kv_cache_block_copies = copies or None
            result = worker.model_runner.execute_step(frame, decode_token_ids=decode_ids)
            torch.npu.synchronize()
            if retained:
                mgr.block_pool.free_blocks(retained)
            return result

        def run(
            mgr: Any, rid: str, prompt: list[int], expected_hit: int
        ) -> tuple[torch.Tensor, torch.Tensor]:
            request = Request(
                rid, list(prompt), SamplingParams(max_tokens=3), None, block_hasher=hasher
            )
            mgr.new_step_starts()
            reused, hit, _ = mgr.get_computed_blocks(request)
            assert hit == expected_hit
            n = len(prompt) - hit
            blocks = mgr.allocate_slots(
                request,
                n,
                num_new_computed_tokens=hit,
                new_computed_blocks=reused,
                num_lookahead_tokens=2,
                delay_cache_blocks=True,
            )
            assert blocks is not None
            reserved = mgr.get_block_ids(rid)
            assert len(reserved[0]) * block_size >= len(prompt) + 2
            request.num_computed_tokens = hit
            frame = SchedulerOutput.make_empty()
            frame.scheduled_new_reqs = [
                NewRequestData.from_request(request, reserved, request.prefill_token_ids)
            ]
            frame.num_scheduled_tokens = {rid: n}
            frame.total_num_scheduled_tokens = n
            if expected_hit:
                for name, tensor in layer_caches.items():
                    for i, page in enumerate(reserved[0][: hit // block_size]):
                        torch.testing.assert_close(
                            tensor[:, page].cpu(), prefix_snapshot[name][i], atol=0, rtol=0
                        )
            prefill = execute(mgr, frame, {})
            if rid == "cold-a":
                for name, tensor in layer_caches.items():
                    prefix_snapshot[name] = tuple(tensor[:, page].cpu() for page in reserved[0][:2])
            if expected_hit:
                for name, tensor in layer_caches.items():
                    for i, page in enumerate(reserved[0][: hit // block_size]):
                        torch.testing.assert_close(
                            tensor[:, page].cpu(), prefix_snapshot[name][i], atol=0, rtol=0
                        )
            assert prefill.req_ids == (rid,)
            assert prefill.logits.shape == (1, hf.vocab_size)
            request.num_computed_tokens = len(prompt)
            mgr.cache_blocks(request, len(prompt))  # only actual Prompt tokens are cached

            token = 42  # externally supplied Decode ID; no ordinary sampling
            request.append_output_token_ids(token)
            mgr.new_step_starts()
            added = mgr.allocate_slots(request, 1, delay_cache_blocks=True)
            assert added is not None
            frame = SchedulerOutput.make_empty()
            frame.scheduled_cached_reqs = CachedRequestData(
                req_ids=[rid],
                new_token_ids=[],
                new_block_ids=[added.get_block_ids(allow_none=True)],
                num_computed_tokens=[request.num_computed_tokens],
                num_output_tokens=[request.num_output_tokens],
            )
            frame.num_scheduled_tokens = {rid: 1}
            frame.total_num_scheduled_tokens = 1
            decode = execute(mgr, frame, {rid: token})
            request.num_computed_tokens += 1
            retire = SchedulerOutput.make_empty()
            retire.finished_req_ids = {rid}
            worker.model_runner.execute_step(retire, decode_token_ids={})
            mgr.free(request)
            return prefill.logits.cpu(), decode.logits.cpu()

        cache = manager(True)
        a = list(range(1, 258))
        b = a[:128] + list(range(1000, 1129))
        cold_a = run(cache, "cold-a", a, 0)
        warm_a = run(cache, "warm-a", a, 256)
        partial_b = run(cache, "partial-b", b, 128)
        cold_b = run(manager(False), "cold-b", b, 0)

        # Independently populate verified cold-prefix bytes on different
        # physical pages and execute identical suffix and Decode shapes without
        # the scheduler or Prefix Cache lookup. All requests have retired.
        def reference(prompt: list[int], hit: int) -> tuple[torch.Tensor, torch.Tensor]:
            pages = (13, 11, 15)
            assert kv.num_blocks > max(pages)
            for name, tensor in layer_caches.items():
                for i, page in enumerate(pages):
                    tensor[:, page].zero_()
                    if i < hit // block_size:
                        tensor[:, page].copy_(prefix_snapshot[name][i])
            table = torch.tensor([pages], dtype=torch.int32, device=worker.device)

            def forward(tokens: list[int], start: int) -> torch.Tensor:
                end = start + len(tokens)
                slots = torch.tensor(
                    [
                        pages[p // block_size] * block_size + p % block_size
                        for p in range(start, end)
                    ],
                    dtype=torch.int32,
                    device=worker.device,
                )
                metadata = AscendAttentionMetadata(
                    (0, len(tokens)), (end,), table, slots, runner._mask()
                )
                return runner._forward(
                    tuple(tokens), tuple(range(start, end)), (len(tokens) - 1,), metadata
                ).cpu()

            return forward(prompt[hit:], hit), forward([42], len(prompt))

        for label, warm, cold, independent in (
            ("full-hit", warm_a, cold_a, reference(a, 256)),
            ("partial-hit", partial_b, cold_b, reference(b, 128)),
        ):
            for stage, actual, expected, same_shape in zip(
                ("prefill", "decode"), warm, cold, independent
            ):
                # Cache reuse must not change logits at the same execution shape.
                torch.testing.assert_close(actual, same_shape, atol=0, rtol=0)
                assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
                diff = (actual.float() - expected.float()).abs()
                rmse = diff.square().mean().sqrt().item()
                cosine = torch.nn.functional.cosine_similarity(
                    actual.float(), expected.float()
                ).item()
                top = len(
                    set(actual.topk(32).indices[0].tolist())
                    & set(expected.topk(32).indices[0].tolist())
                )
                print(
                    f"{label}/{stage}: max_abs={diff.max().item():.6f}, rmse={rmse:.6f}, cosine={cosine:.8f}, top32_overlap={top}, same_shape_exact=True"
                )
                # Different prefill lengths use different low-precision matmul
                # shapes. Check overall agreement separately from exact reuse.
                assert cosine >= 0.999
    finally:
        worker.shutdown()
