# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disallow-untyped-decorators=False

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from vllm.v1.attention.backend import AttentionCGSupport

from vllm_gr.platforms.musa import attention as musa_attention
from vllm_gr.platforms.musa.attention import EAGER_BEAM_ATTENTION, eager_paged_prefill
from vllm_gr.v1.attention.backends.beam_attn_metadata import BeamAttentionMetadata
from vllm_gr.v1.attention.backends.musa.beam_attn import MUSABeamAttentionBackend

pytestmark = [pytest.mark.cpu_test, pytest.mark.l2]


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("routing", ["identity", "materialized_identity", "remapped"])
@pytest.mark.parametrize("has_num_reqs", [True, False])
@pytest.mark.parametrize("capturing", [False, True], ids=["eager", "capture"])
def test_musa_beam_decode_isolates_requests(
    batch_size: int,
    routing: str,
    has_num_reqs: bool,
    capturing: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_current_stream_capturing=lambda: capturing), raising=False
    )
    rng = torch.Generator().manual_seed(8)
    width, kv_heads, query_heads, dim = 3, 2, 4, 4
    rows = batch_size * width
    query = torch.randn(rows + 1, query_heads, dim, generator=rng)
    active = torch.tensor([True, False, True] * batch_size)
    if routing == "remapped":
        prefix_rows = torch.arange(1, rows + 1).flip(0)
        padding_row = 0
    else:
        prefix_rows = torch.arange(rows)
        padding_row = rows
    query[prefix_rows[~active]] = torch.nan
    key_cache = torch.randn(5, 2, kv_heads, dim, generator=rng)
    value_cache = torch.randn(5, 2, kv_heads, dim, generator=rng)
    key_cache[0].fill_(torch.nan)
    value_cache[0].fill_(torch.nan)
    key_cache[1, 1].fill_(torch.nan)
    value_cache[1, 1].fill_(torch.nan)
    key_cache[2, 1].fill_(torch.nan)
    value_cache[2, 1].fill_(torch.nan)
    blocks = torch.tensor([[4, 1, -1], [2, -1, -1]])[:batch_size]
    prefix_lengths = [3, 1][:batch_size]
    suffix_length = 2
    slot = 1 if batch_size == 1 else 0
    key_pool = torch.randn(2, rows + 1, kv_heads, 3, dim, generator=rng)
    value_pool = torch.randn(2, rows + 1, kv_heads, 3, dim, generator=rng)
    for pool in (key_pool, value_pool):
        pool[1 - slot].fill_(torch.nan)
        pool[slot, :rows, :, suffix_length:].fill_(torch.nan)
        pool[slot, :rows][~active] = torch.nan

    session = SimpleNamespace(
        slot=slot,
        beam_width=rows,
        context=SimpleNamespace(decode_step_buf=torch.tensor([suffix_length - 1])),
    )
    if batch_size > 1:
        session.request_width = width
    metadata = SimpleNamespace(
        std_indices=None,
        num_reqs=batch_size if has_num_reqs else 0,
        prefix_indices=prefix_rows.int(),
        prefix_rows_are_identity=routing == "identity",
        beam_session=session,
        incremental_suffix_kv_len=1 if capturing else suffix_length,
        prefix_block_table=blocks,
        prefix_seqlens_kv_cpu=[1] * batch_size if capturing else prefix_lengths,
        prefix_seqlens_kv_device=torch.tensor(prefix_lengths),
        beam_active_mask=active,
    )
    output = torch.full_like(query, -100)
    scale = dim**-0.5
    impl = MUSABeamAttentionBackend.get_impl_cls()(
        num_heads=query_heads,
        head_size=dim,
        scale=scale,
        num_kv_heads=kv_heads,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
    )
    impl._run_cascade_attention(
        output,
        query,
        key_cache,
        value_cache,
        metadata,
        beam_pool=SimpleNamespace(unshared_key=key_pool, unshared_value=value_pool),
    )

    expected = torch.zeros_like(query[:rows])
    for row in active.nonzero().flatten().tolist():
        request = row // width
        prefix_length = prefix_lengths[request]
        prompt_pages = blocks[request, : (prefix_length + 1) // 2]
        key = torch.cat(
            (
                key_cache[prompt_pages].flatten(0, 1)[:prefix_length],
                key_pool[slot, row, :, :suffix_length].transpose(0, 1),
            )
        ).repeat_interleave(query_heads // kv_heads, dim=1)
        value = torch.cat(
            (
                value_cache[prompt_pages].flatten(0, 1)[:prefix_length],
                value_pool[slot, row, :, :suffix_length].transpose(0, 1),
            )
        ).repeat_interleave(query_heads // kv_heads, dim=1)
        weights = ((key * query[prefix_rows[row]]).sum(dim=-1) * scale).softmax(dim=0)
        expected[row] = (weights[..., None] * value).sum(dim=0)
    torch.testing.assert_close(output[prefix_rows], expected)
    torch.testing.assert_close(output[padding_row], torch.full_like(output[padding_row], -100))


@pytest.mark.parametrize("has_valid_slots", [True, False])
@pytest.mark.parametrize(
    ("projection_dtype", "cache_dtype", "cache_dtype_name"),
    [
        (torch.bfloat16, torch.bfloat16, "auto"),
        (torch.bfloat16, torch.float16, "float16"),
        (torch.float16, torch.bfloat16, "bfloat16"),
    ],
)
def test_musa_write_paged_kv_preserves_strides_and_skips_padding(
    has_valid_slots: bool,
    projection_dtype: torch.dtype,
    cache_dtype: torch.dtype,
    cache_dtype_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_current_stream_capturing=lambda: False), raising=False
    )
    key = torch.linspace(-1, 1, 4 * 2 * 3, dtype=projection_dtype).reshape(4, 2, 3)
    value = -key
    key_storage = torch.full((3, 2, 2, 3), -100.0, dtype=cache_dtype)
    value_storage = torch.full_like(key_storage, 100.0)
    key_cache = key_storage.transpose(1, 2)
    value_cache = value_storage.transpose(1, 2)
    slots = torch.tensor([5, -1, 0] if has_valid_slots else [-1, -1, -1], dtype=torch.int64)
    expected_key = key_storage.clone()
    expected_value = value_storage.clone()
    if has_valid_slots:
        expected_key[2, :, 1] = key[0]
        expected_value[2, :, 1] = value[0]
        expected_key[0, :, 0] = key[2]
        expected_value[0, :, 0] = value[2]

    impl = MUSABeamAttentionBackend.get_impl_cls()(
        num_heads=2,
        head_size=3,
        scale=1.0,
        num_kv_heads=2,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype=cache_dtype_name,
    )
    impl._cache_kv(
        SimpleNamespace(), key, value, key_cache, value_cache, SimpleNamespace(slot_mapping=slots)
    )

    torch.testing.assert_close(key_storage, expected_key)
    torch.testing.assert_close(value_storage, expected_value)


def test_musa_write_paged_kv_rejects_quantized_cache() -> None:
    tensor = torch.ones(1, 1, 1, 1)
    with pytest.raises(ValueError, match="requires unquantized KV"):
        EAGER_BEAM_ATTENTION.reshape_and_cache(
            tensor[0], tensor[0], tensor, tensor, torch.tensor([0]), "fp8", None, None
        )


@pytest.mark.parametrize(
    ("projection_dtype", "cache_dtype", "cache_dtype_name"),
    [
        (torch.bfloat16, torch.bfloat16, "auto"),
        (torch.float16, torch.float16, "auto"),
        (torch.bfloat16, torch.float16, "float16"),
        (torch.float16, torch.bfloat16, "bfloat16"),
    ],
)
def test_musa_prefill_capture_uses_cache_dtype(
    projection_dtype: torch.dtype,
    cache_dtype: torch.dtype,
    cache_dtype_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_current_stream_capturing=lambda: True), raising=False
    )
    query = torch.linspace(-1, 1, 64, dtype=projection_dtype).view(1, 1, 64)
    key = query + 1
    value = -key
    output = torch.full_like(query, torch.nan)
    cache = torch.zeros(1, 1, 16, 128, dtype=cache_dtype)
    calls: list[str] = []
    metadata = BeamAttentionMetadata(
        num_actual_tokens=1,
        max_query_len=1,
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        max_seq_len=1,
        seq_lens=torch.tensor([1], dtype=torch.int32),
        block_table=torch.tensor([[0]], dtype=torch.int32),
        slot_mapping=torch.tensor([0]),
        is_prefill_graph_exec=True,
    )

    def native_write(
        k: torch.Tensor,
        v: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        *_: object,
    ) -> None:
        calls.append("write")
        assert slot_mapping is metadata.slot_mapping
        torch.testing.assert_close(k, key.to(cache_dtype))
        torch.testing.assert_close(v, value.to(cache_dtype))
        k_cache[0, :1].copy_(k)
        v_cache[0, :1].copy_(v)

    def native_attention(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor, **kwargs: object
    ) -> None:
        calls.append("attention")
        assert q.dtype == k.dtype == v.dtype == out.dtype == cache_dtype
        assert kwargs["block_table"] is metadata.block_table
        torch.testing.assert_close(q, query.to(cache_dtype))
        torch.testing.assert_close(k[0, :1], key.to(cache_dtype))
        if projection_dtype == cache_dtype:
            assert q is query and out is output
        # With a single visible token, attention returns its cached value.
        out.copy_(v[0, :1])

    monkeypatch.setattr("vllm._custom_ops.reshape_and_cache_flash", native_write)
    flash = ModuleType("flash_attn_interface")
    monkeypatch.setattr(flash, "flash_attn_varlen_func", native_attention, raising=False)
    monkeypatch.setitem(sys.modules, flash.__name__, flash)
    impl = MUSABeamAttentionBackend.get_impl_cls()(1, 64, 0.125, 1, None, None, cache_dtype_name)
    result = impl.forward(torch.nn.Module(), query, key, value, cache, metadata, output)
    assert calls == ["write", "attention"]
    assert result is output
    torch.testing.assert_close(output, value.to(cache_dtype).to(projection_dtype))


@pytest.mark.parametrize("has_cpu_metadata", [True, False])
def test_musa_eager_prefill_ignores_padded_requests(
    has_cpu_metadata: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        torch, "musa", SimpleNamespace(is_current_stream_capturing=lambda: False), raising=False
    )
    query = torch.zeros(4, 2, 1)
    key_pages = torch.zeros(3, 2, 1, 1)
    value_pages = torch.tensor([2.0, 6.0, 10.0, 14.0, 20.0, 28.0]).view_as(key_pages)
    output = torch.full_like(query, -1)
    offsets = [0, 2, 2, 3]
    lengths = [3, 0, 2]
    query_start_loc = torch.tensor([*offsets, 4])
    seq_lens = torch.tensor([*lengths, 1])

    if has_cpu_metadata:

        def unexpected_tolist() -> None:
            pytest.fail("Prefill should use existing CPU metadata")

        monkeypatch.setattr(query_start_loc, "tolist", unexpected_tolist)
        monkeypatch.setattr(seq_lens, "tolist", unexpected_tolist)
    metadata = SimpleNamespace(
        num_reqs=3,
        query_start_loc=query_start_loc,
        seq_lens=seq_lens,
        query_start_loc_cpu=offsets if has_cpu_metadata else None,
        seq_lens_cpu=lengths if has_cpu_metadata else None,
        block_table=torch.tensor([[1, 0], [0, 0], [2, 0]]),
        causal=True,
    )

    EAGER_BEAM_ATTENTION.prefill_attention(
        output=output,
        query=query,
        key_cache=key_pages,
        value_cache=value_pages,
        attn_metadata=metadata,
        sliding_window_size=None,
        scale=1.0,
        logits_soft_cap=None,
        vllm_flash_attn_version=None,
    )

    expected = torch.tensor([12.0, 26.0 / 3.0, 24.0, -1.0]).view(-1, 1, 1)
    torch.testing.assert_close(output, expected.expand_as(output))


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("cached_length", [0, 3])
def test_musa_eager_paged_prefill_bounds_score_chunks(
    causal: bool, cached_length: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = torch.Generator().manual_seed(11)
    query = torch.randn(5, 4, 4, generator=rng, dtype=torch.float16)
    key_pages = torch.randn(4, 3, 2, 4, generator=rng, dtype=query.dtype)
    value_pages = torch.randn(4, 3, 2, 4, generator=rng, dtype=query.dtype)
    sequence_length = cached_length + query.shape[0]
    block_table = torch.tensor([2, 0, 1, 3], dtype=torch.int32)
    for pages in (key_pages, value_pages):
        for position in range(sequence_length, block_table.numel() * pages.shape[1]):
            page, offset = divmod(position, pages.shape[1])
            pages[block_table[page], offset].fill_(torch.nan)
    scale = query.shape[-1] ** -0.5
    row_score_elements = sequence_length * query.shape[1]
    score_elements: list[int] = []
    einsum = torch.einsum

    def record_scores(equation: str, *operands: torch.Tensor) -> torch.Tensor:
        result = einsum(equation, *operands)
        if equation.startswith("qhgd,khd->"):
            assert result.is_contiguous()
            score_elements.append(result.numel())
        return result

    monkeypatch.setattr(torch, "einsum", record_scores)
    monkeypatch.setattr(musa_attention, "_PREFILL_MAX_SCORE_ELEMENTS", 2 * row_score_elements)
    output = eager_paged_prefill(
        query, key_pages, value_pages, block_table, sequence_length, scale, causal
    )
    assert score_elements == [2 * row_score_elements, 2 * row_score_elements, row_score_elements]

    keys = key_pages[block_table].flatten(0, 1)[:sequence_length]
    values = value_pages[block_table].flatten(0, 1)[:sequence_length]
    keys = keys.float().repeat_interleave(2, dim=1).transpose(0, 1)
    values = values.float().repeat_interleave(2, dim=1).transpose(0, 1)
    expected = []
    for row in range(len(query)):
        visible = cached_length + row + 1 if causal else sequence_length
        expected.append(
            torch.nn.functional.scaled_dot_product_attention(
                query[row].float().unsqueeze(1), keys[:, :visible], values[:, :visible], scale=scale
            ).squeeze(1)
        )
    torch.testing.assert_close(output, torch.stack(expected).to(query.dtype))


@pytest.mark.parametrize("sequence_length", [0, 3])
def test_musa_eager_paged_prefill_accepts_empty_query(sequence_length: int) -> None:
    query = torch.empty((0, 4, 8), dtype=torch.float16)
    pages = torch.zeros((2, 2, 2, 8), dtype=query.dtype)
    block_table = torch.tensor([0, 1], dtype=torch.int32)

    output = eager_paged_prefill(query, pages, pages, block_table, sequence_length, 1.0, True)

    torch.testing.assert_close(output, query)


def test_musa_eager_builder_disables_native_cudagraph_capture() -> None:
    builder = MUSABeamAttentionBackend.get_builder_cls()

    assert builder._cudagraph_support is AttentionCGSupport.NEVER
