# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Replay real V2 FIA graphs at the padded prefix-cache boundary."""

from types import SimpleNamespace

import pytest
import torch

pytestmark = [pytest.mark.l2, pytest.mark.npu_test]


def test_prefill_graph_cached_kv_boundary_and_bsnd(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")

    from vllm_gr.config import GRConfig
    from vllm_gr.config.models import DeploymentOptions
    from vllm_gr.v1.attention.backends.ascend_v2 import (
        AscendAttentionMetadata,
        AscendBeamAttentionImpl,
        create_causal_mask,
    )
    from vllm_gr.v1.worker.npu.v2.acl_graph import AscendGraphManager

    device = torch.device("npu")
    gr = GRConfig(
        beam_graph_enabled=False,
        deployment=DeploymentOptions(
            prefill_graph_enabled=True, prefill_token_buckets=(128, 512), beam_batch_sizes=(1, 2, 4)
        ),
    )
    config = SimpleNamespace(
        additional_config={},
        model_config=SimpleNamespace(max_model_len=8192),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=512, max_num_seqs=4),
    )
    gr.write_to_vllm_config(config)
    num_blocks, block_size = 256, 128
    # A single attention layer makes the actual graph capture, FIA updates
    # and eager fallback small enough to run without loading model weights.
    mask = create_causal_mask(device)
    runner = SimpleNamespace(
        vllm_config=config,
        device=device,
        kv_cache=SimpleNamespace(num_blocks=num_blocks, block_size=block_size),
        synchronize=lambda: torch.npu.synchronize(device),
        _mask=lambda: mask,
    )
    manager = AscendGraphManager(runner, gr, {"bsnd_capture_specs": "128,1;512,2"})
    cache = torch.zeros(
        (2, num_blocks + manager.extra_blocks, block_size, 1, 128),
        dtype=torch.float16,
        device=device,
    )
    attn = SimpleNamespace(num_heads=2, num_kv_heads=1, scale=128**-0.5)
    generator = torch.Generator().manual_seed(15)
    embedding = torch.randn((32, 2, 128), generator=generator).to(device, torch.float16)

    def forward(
        ids: torch.Tensor, positions: torch.Tensor, meta: AscendAttentionMetadata
    ) -> torch.Tensor:
        query = embedding[(ids + positions) % len(embedding)]
        key = query[:, :1].contiguous()
        value = query[:, 1:].contiguous()
        return AscendBeamAttentionImpl.forward(
            attn, None, query, key, value, cache, meta, output=torch.empty_like(query)
        )

    runner._forward_hidden = forward
    try:
        assert manager.capture_startup()
        status = manager.status()
        assert (128, 1) in status["gr_prefill_captures"]
        assert status["gr_prefill_kv_bounds"]["128:1"] == 8192
        assert status["gr_prefill_dispatches"] == {}
        first_tnd = None
        for queries, cached, layout, managed in (
            ((116,), 8064, "TND", False),  # 8180 + 12 = 8192
            ((116,) * 4, 8064, None, False),  # 8180 + 48 > 8192
            ((116,), 8064, "TND", False),  # safe replay after the rejected update
            ((116,) * 4, 128, "TND", False),  # 244 + 48 crosses into a private scratch page
            ((116, 116, 116, 128), 128, "TND", False),  # aligned tail with a cached prefix
            ((100, 125), 0, "BSND", False),  # unequal rows need safe scratch and compaction
            ((128,), 0, "BSND", False),
            ((128,), 0, "TND", True),  # managed cold misses bypass eligible BSND
            ((128,), 128, "TND", True),
            ((127,), 128, None, True),  # managed hits reject a padded TND bucket
        ):
            batch = len(queries)
            starts = [0]
            for count in queries:
                starts.append(starts[-1] + count)
            positions = torch.cat([torch.arange(cached, cached + n) for n in queries]).to(device)
            ids = torch.arange(starts[-1], device=device)
            slots = torch.cat(
                [
                    torch.arange(i * 8192 + cached, i * 8192 + cached + n)
                    for i, n in enumerate(queries)
                ]
            ).to(device, torch.int32)
            table = torch.arange(batch * 64, device=device, dtype=torch.int32).view(batch, 64)
            meta = AscendAttentionMetadata(
                tuple(starts), tuple(cached + n for n in queries), table, slots, mask
            )
            if first_tnd is None:
                first_tnd = (ids, positions, meta)
            expected = forward(ids, positions, meta)
            before = dict(manager.replays)
            dispatches = manager.status()["gr_prefill_dispatches"]
            misses = manager.misses
            actual = manager.replay(
                ids, positions, meta, user_kv_prefill_tokens=meta.seq_lens[0] if managed else None
            )
            if layout is None:
                assert actual is None
                assert manager.misses == misses + 1
            else:
                assert actual is not None
                torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)
                if layout == "TND":
                    _, bucket = manager.last_prefill_replay
                    entry = manager.prefill[("TND", bucket, 0)]
                    total = ids.numel()
                    torch.testing.assert_close(entry.slots[:total], slots)
                    padding_slots = entry.slots[total:].tolist()
                    first_scratch_slot = num_blocks * block_size
                    assert sorted(padding_slots) == list(
                        range(first_scratch_slot, first_scratch_slot + len(padding_slots))
                    )
                    last_length = meta.seq_lens[-1]
                    old_pages = (last_length + block_size - 1) // block_size
                    row = entry.block_table[batch - 1].tolist()
                    assert row[:old_pages] == table[-1, :old_pages].tolist()
                    for position, slot in enumerate(padding_slots, start=last_length):
                        page, offset = divmod(position, block_size)
                        if page >= old_pages:
                            assert row[page] >= num_blocks
                            assert slot == row[page] * block_size + offset
                before[layout] += 1
                key = f"replay:{batch}"
                dispatches[key] = dispatches.get(key, 0) + 1
                assert manager.misses == misses
            assert manager.replays == before
            assert manager.status()["gr_prefill_dispatches"] == dispatches
        assert first_tnd is not None
        failure = RuntimeError("partial FIA task update")

        def fail_update(*args: object) -> None:
            raise failure

        monkeypatch.setattr(type(manager.prefill[("TND", 128, 0)]), "update", fail_update)
        replays = dict(manager.replays)
        with pytest.raises(RuntimeError, match="partial FIA") as error:
            manager.replay(*first_tnd)
        assert error.value is failure
        with pytest.raises(RuntimeError, match="restart the worker") as error:
            manager.replay(*first_tnd)
        assert error.value.__cause__ is failure
        assert manager.replays == replays
    finally:
        manager.close()
