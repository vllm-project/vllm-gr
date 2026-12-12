# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host contracts for the owned ACL Graph staging and dispatch paths."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

pytestmark = pytest.mark.l1


@pytest.fixture  # type: ignore[misc]
def graph_module() -> Any:
    pytest.importorskip("vllm")
    from vllm_gr.platforms.npu import acl_graph

    return acl_graph


def test_tnd_and_bsnd_planning(graph_module: Any) -> None:
    m = graph_module
    assert m.padded_tnd_lengths((0, 2, 5), (130, 127), 8) == ([2, 8], [130, 130])
    assert m.parse_bsnd_specs("8,2;16,4;8,2", (8, 16)) == ((8, 2), (16, 4))
    with pytest.raises(ValueError):
        m.parse_bsnd_specs("8,3", (8,))
    with pytest.raises(ValueError):
        m.padded_tnd_lengths((0, 3), (3,), 2)


def test_decode_updates_stable_binding_and_miss(graph_module: Any) -> None:
    m = graph_module
    manager = m.AscendGraphManager.__new__(m.AscendGraphManager)
    manager.steps = 3
    manager.cols = 4
    manager.misses = 0
    manager.replays = {"decode": 0}
    bank = m.PackedSuffixKV(("layer",), 1, 2, 1, 3, 1, device="cpu", dtype=torch.float32)
    target = m.BeamDecodeMetadata(
        torch.zeros(1, 4, dtype=torch.int32),
        torch.zeros(1, dtype=torch.int32),
        bank.caches,
        0,
        step_tensor=torch.ones(1, dtype=torch.int32),
        beam_slots=torch.zeros(1, dtype=torch.int32),
    )
    entry = m.DecodeGraph(
        torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.long), target, bank
    )

    def replay() -> None:
        index = target.step_tensor.item() - 1
        for tensor in target.suffix_caches["layer"]:
            tensor[..., index, :].copy_(entry.ids.reshape(1, 2, 1, 1))
        entry.output.copy_(entry.ids[:, None])

    # Reset a reused captured bank before the first Decode of a new session.
    bank.storage.fill_(float("nan"))
    bank.reset()
    bank.storage[..., :1, :].fill_(7)
    entry.graph = SimpleNamespace(replay=replay)
    entry.output = torch.zeros(2, 1, dtype=torch.long)
    manager.decode = {(1, 2): entry}
    assert manager.decode_bank(1, 2, 3) is bank
    assert manager.decode_bank(1, 2, 2) is None
    src = bank.caches["layer"]
    suffix_addresses = [t.data_ptr() for t in src]
    metadata = m.BeamDecodeMetadata(
        torch.tensor([[3, 5]], dtype=torch.int32),
        torch.tensor([250], dtype=torch.int32),
        bank.caches,
        1,
    )
    pointer = entry.ids.data_ptr()
    output = manager._replay_decode(torch.tensor([8, 9]), torch.tensor([250, 250]), metadata)
    assert output.tolist() == [[8], [9]]
    assert target.block_table.tolist() == [[3, 5, 0, 0]]
    assert target.prefix_lens.tolist() == [250]
    assert target.step_tensor.tolist() == [2]
    assert entry.ids.data_ptr() == pointer
    assert src[0].reshape(2, 3).tolist() == [[7, 8, 0], [7, 9, 0]]
    assert suffix_addresses == [t.data_ptr() for t in bank.caches["layer"]]
    assert manager.replays["decode"] == 1
    assert all(torch.count_nonzero(t[..., 2:, :]) == 0 for t in target.suffix_caches["layer"])
    assert manager._replay_decode(torch.tensor([1]), torch.tensor([1]), metadata) is None
    assert manager.misses == 1
    # Matching geometry but a different bank must execute eager, not replay
    # with stale captured pointers.
    metadata.suffix_caches = {"layer": tuple(t.clone() for t in src)}
    assert manager._replay_decode(torch.tensor([8, 9]), torch.tensor([250, 250]), metadata) is None
    assert manager.misses == 2


def _prefill_entry(m: Any, layout: str, capacity: int = 8) -> Any:
    entry = m.PrefillGraph(
        layout,
        capacity,
        2,
        torch.zeros(capacity, dtype=torch.long),
        torch.zeros(capacity, dtype=torch.long),
        torch.zeros(capacity, dtype=torch.int32),
        torch.arange(1000, 1000 + capacity, dtype=torch.int32),
        torch.zeros(2, 4, dtype=torch.int32),
        512,
    )
    entry.output = torch.zeros(capacity, 1, dtype=torch.long)
    entry.compact = torch.empty_like(entry.output)
    entry.graph = SimpleNamespace(replay=lambda: entry.output.copy_(entry.ids[:, None]))
    return entry


def test_fixed_regions_bsnd_without_prefix(graph_module: Any) -> None:
    m = graph_module
    manager = m.AscendGraphManager.__new__(m.AscendGraphManager)
    manager.replays = {"BSND": 0}
    manager.bsnd_specs = ((8, 2),)
    entry = _prefill_entry(m, "BSND")
    manager.prefill = {("BSND", 8, 2): entry}
    metadata = m.AscendAttentionMetadata(
        (0, 2, 5),
        (2, 3),
        torch.tensor([[1], [2]], dtype=torch.int32),
        torch.tensor([128, 129, 256, 257, 258], dtype=torch.int32),
    )
    out = manager._replay_prefill(torch.arange(1, 6), torch.arange(5), metadata)
    assert entry.ids.tolist() == [1, 2, 0, 0, 3, 4, 5, 0]
    assert entry.slots.tolist() == [128, 129, 1002, 1003, 256, 257, 258, 1007]
    assert entry.slots.unique().numel() == 8
    assert out[:, 0].tolist() == [1, 2, 3, 4, 5]
    assert manager.replays["BSND"] == 1


def test_prefix_hit_uses_tnd_and_updates_real_kv_lengths(graph_module: Any) -> None:
    m = graph_module
    manager = m.AscendGraphManager.__new__(m.AscendGraphManager)
    manager.replays = {"TND": 0}
    manager.misses = 0
    manager.bsnd_specs = ((8, 2),)
    manager.buckets = (8,)
    manager.max_batch = 2
    manager.max_kvlen = 512
    manager.cols = 4
    manager.update_stream = object()
    manager.device = torch.device("cpu")
    manager.runner = SimpleNamespace(kv_cache=SimpleNamespace(num_blocks=10, block_size=128))
    entry = _prefill_entry(m, "TND")
    updates = []
    entry.update = lambda stream, q, kv, table: updates.append((q, kv, table.clone()))
    manager.prefill = {("TND", 8, 0): entry}
    metadata = m.AscendAttentionMetadata(
        (0, 2, 5),
        (130, 127),
        torch.tensor([[1, 2], [3, 0]], dtype=torch.int32),
        torch.tensor([256, 257, 508, 509, 510], dtype=torch.int32),
    )
    pointer = entry.block_table.data_ptr()
    output = manager._replay_prefill(torch.arange(1, 6), torch.arange(5), metadata)
    assert updates[0][:2] == ([2, 8], [130, 130])
    assert updates[0][2].tolist() == [[1, 2, 0, 0], [3, 10, 0, 0]]
    assert entry.block_table.data_ptr() == pointer
    assert output[:, 0].tolist() == [1, 2, 3, 4, 5]
    assert manager.replays["TND"] == 1


def test_managed_prefill_requires_exact_tnd_without_padding(graph_module: Any) -> None:
    m = graph_module
    manager = m.AscendGraphManager.__new__(m.AscendGraphManager)
    manager.replays = {"TND": 0, "BSND": 0}
    manager.misses = 0
    manager.bsnd_specs = ((8, 1),)
    manager.buckets = (8,)
    manager.max_batch = 2
    manager.max_kvlen = 512
    manager.cols = 4
    manager.update_stream = object()
    manager.device = torch.device("cpu")
    manager.runner = SimpleNamespace(kv_cache=SimpleNamespace(num_blocks=10, block_size=128))
    entry = _prefill_entry(m, "TND")
    updates = []
    entry.update = lambda stream, q, kv, table: updates.append((q, kv, table.clone()))
    manager.prefill = {("TND", 8, 0): entry, ("BSND", 8, 1): _prefill_entry(m, "BSND")}
    for query, prompt in ((5, 133), (8, 136)):
        metadata = m.AscendAttentionMetadata(
            (0, query),
            (prompt,),
            torch.tensor([[1, 2]], dtype=torch.int32),
            torch.arange(256, 256 + query, dtype=torch.int32),
        )
        result = manager._replay_prefill(
            torch.arange(query),
            torch.arange(prompt - query, prompt),
            metadata,
            user_kv_prefill_tokens=prompt,
        )
        if query == 5:
            assert result is None  # A larger padded capture is not a managed replay.
        else:
            assert result[:, 0].tolist() == list(range(query))
    assert updates[0][:2] == ([8], [136])
    assert updates[0][2].tolist() == [[1, 2, 0, 0]]
    assert manager.replays == {"TND": 1, "BSND": 0}


def test_close_discards_captured_storage(graph_module: Any) -> None:
    m = graph_module
    manager = m.AscendGraphManager.__new__(m.AscendGraphManager)
    events = []
    manager.runner = SimpleNamespace(synchronize=lambda: events.append("sync"))
    graph = SimpleNamespace(reset=lambda: events.append("reset"))
    manager.decode = {(1, 2): SimpleNamespace(graph=graph)}
    manager.prefill = {}
    manager.piecewise = None
    manager._static_kernel_initialized = False
    manager.captured = True
    manager.pool = manager.capture_stream = manager.update_stream = object()
    manager.close()
    assert events == ["sync", "reset"]
    assert not manager.decode and not manager.captured


def test_decode_bank_reservation_counts_every_captured_width(graph_module: Any) -> None:
    m = graph_module
    manager = m.AscendGraphManager.__new__(m.AscendGraphManager)
    manager.extra_blocks = 3
    manager.decode_shapes = ((2, 32), (2, 16))
    manager.steps = 2
    spec = SimpleNamespace(page_size_bytes=100, num_kv_heads=8, head_size=128, dtype=torch.bfloat16)
    assert manager.reserved_bytes({"layer": spec}) == 300 + 2 * (64 + 32) * 2 * 8 * 128 * 2


def test_exact_bsnd_bucket_reuses_whole_graph_output(graph_module: Any) -> None:
    m = graph_module
    manager = m.AscendGraphManager.__new__(m.AscendGraphManager)
    manager.replays = {"BSND": 0}
    manager.bsnd_specs = m.parse_bsnd_specs("16,2;8,2", (8, 16))
    entry = _prefill_entry(m, "BSND")
    manager.prefill = {
        ("BSND", 8, 2): entry,
        ("BSND", 16, 2): _prefill_entry(m, "BSND", 16),
    }
    ids = torch.arange(1, 9)
    positions = torch.arange(4).repeat(2)
    slots = torch.tensor([128, 129, 130, 131, 256, 257, 258, 259], dtype=torch.int32)
    metadata = m.AscendAttentionMetadata(
        (0, 4, 8), (4, 4), torch.tensor([[1], [2]], dtype=torch.int32), slots
    )
    output = manager._replay_prefill(ids, positions, metadata)
    assert output is entry.output
    assert torch.equal(entry.ids, ids)
    assert torch.equal(entry.positions, positions)
    assert torch.equal(entry.slots, slots)
    assert torch.equal(output[:, 0], ids)
    assert manager.replays["BSND"] == 1


def test_smallest_exact_tnd_bucket_keeps_prefix_lengths(graph_module: Any) -> None:
    m = graph_module
    manager = m.AscendGraphManager.__new__(m.AscendGraphManager)
    manager.replays = {"TND": 0}
    manager.misses = 0
    manager.bsnd_specs = ()
    manager.buckets = (2, 8)
    manager.max_batch = 2
    manager.max_kvlen = 512
    manager.cols = 4
    manager.update_stream = object()
    manager.device = torch.device("cpu")
    manager.runner = SimpleNamespace(kv_cache=SimpleNamespace(num_blocks=10, block_size=128))
    entry = _prefill_entry(m, "TND", 2)
    entry.block_table.fill_(9)
    updates = []
    entry.update = lambda stream, q, kv, table: updates.append((q, kv, table.clone()))
    manager.prefill = {("TND", 2, 0): entry, ("TND", 8, 0): _prefill_entry(m, "TND")}
    metadata = m.AscendAttentionMetadata(
        (0, 1, 2),
        (129, 129),
        torch.tensor([[1, 2], [3, 4]], dtype=torch.int32),
        torch.tensor([256, 512], dtype=torch.int32),
    )
    output = manager._replay_prefill(torch.tensor([11, 22]), torch.tensor([128, 128]), metadata)
    assert output[:, 0].tolist() == [11, 22]
    assert output.data_ptr() == entry.output.data_ptr()
    assert entry.slots.tolist() == [256, 512]
    assert updates[0][:2] == ([1, 2], [129, 129])
    assert updates[0][2].tolist() == [[1, 2, 0, 0], [3, 4, 0, 0]]
    assert manager.replays["TND"] == 1


def _multi_batch_graph_manager(m: Any, max_seqs: int = 4, max_rows: int = 16) -> Any:
    config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=512),
        scheduler_config=SimpleNamespace(max_num_seqs=max_seqs, max_num_batched_tokens=max_rows),
    )
    cache = SimpleNamespace(caches={"layer": torch.zeros(2, 1, 128, 1, 8, dtype=torch.float16)})
    runner = SimpleNamespace(
        device=torch.device("cpu"), vllm_config=config, kv_cache=cache, synchronize=lambda: None
    )
    deployment = SimpleNamespace(
        beam_batch_sizes=(1, 2, 4), prefill_kv_bound=None, prefill_graph_enabled=False
    )
    gr = SimpleNamespace(
        beam_graph_active=True,
        beam_max_width=4,
        beam_max_decode_steps=3,
        deployment=deployment,
    )
    return m.AscendGraphManager(runner, gr, {"decode_graph_widths": [2]})


def test_multi_batch_exact_banks_reserved_and_reused(graph_module: Any) -> None:
    m = graph_module
    manager = _multi_batch_graph_manager(m)
    assert manager.decode_shapes == ((4, 4), (4, 2), (2, 4), (2, 2), (1, 4), (1, 2))
    spec = SimpleNamespace(page_size_bytes=4096, num_kv_heads=1, head_size=8, dtype=torch.float16)
    expected = 2 * sum(b * w for b, w in manager.decode_shapes) * 2 * 1 * 8 * 2
    assert manager.reserved_bytes({"layer": spec}) == expected
    reset = []

    def capture(entry: Any, metadata: Any) -> None:
        entry.output = torch.zeros((entry.ids.numel(), 1), dtype=torch.long)
        entry.graph = SimpleNamespace(
            replay=lambda: entry.output.copy_(entry.ids[:, None]),
            reset=lambda: reset.append(entry),
        )

    manager._capture = capture
    for batch, width in manager.decode_shapes:
        manager._capture_decode(batch, width)
    banks = {key: entry.suffix_bank for key, entry in manager.decode.items()}
    assert len({bank.storage.data_ptr() for bank in banks.values()}) == len(banks)
    assert (
        sum(bank.storage.numel() * bank.storage.element_size() for bank in banks.values())
        == expected
    )
    for batch, width in ((1, 2), (4, 4), (2, 2), (1, 2)):
        bank = manager.decode_bank(batch, width, manager.steps)
        assert bank is banks[batch, width]
        entry = manager.decode[batch, width]
        ids = torch.arange(batch * width)
        metadata = m.BeamDecodeMetadata(
            torch.arange(batch, dtype=torch.int32)[:, None],
            torch.arange(1, batch + 1, dtype=torch.int32),
            bank.caches,
            0,
        )
        output = manager._replay_decode(ids, ids, metadata)
        assert output is entry.output and torch.equal(output[:, 0], ids)
    assert manager.replays["decode"] == 4
    assert manager.decode_bank(3, 2, manager.steps) is None
    uncaptured = m.PackedSuffixKV.from_cache(
        manager.runner.kv_cache.caches, 3, 2, manager.steps, manager.device
    )
    metadata = m.BeamDecodeMetadata(
        torch.zeros((3, 1), dtype=torch.int32),
        torch.ones(3, dtype=torch.int32),
        uncaptured.caches,
        0,
    )
    assert (
        manager._replay_decode(
            torch.zeros(6, dtype=torch.long), torch.zeros(6, dtype=torch.long), metadata
        )
        is None
    )
    assert manager.misses == 1
    manager.close()
    assert len(reset) == len(banks) and not manager.decode


@pytest.mark.parametrize(  # type: ignore[misc]
    ("max_seqs", "max_rows", "expected"),
    [
        (2, 8, ((2, 4), (2, 2), (1, 4), (1, 2))),
        (4, 8, ((4, 2), (2, 4), (2, 2), (1, 4), (1, 2))),
    ],
)
def test_decode_capture_respects_native_seq_and_row_limits(
    graph_module: Any, max_seqs: int, max_rows: int, expected: tuple[tuple[int, int], ...]
) -> None:
    manager = _multi_batch_graph_manager(graph_module, max_seqs, max_rows)
    assert manager.decode_shapes == expected
