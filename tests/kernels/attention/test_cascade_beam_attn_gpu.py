# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm


import os
from types import SimpleNamespace

import pytest
import torch

# Skip before importing CUDA-only dependencies or newer vLLM GPU APIs.
if os.environ.get("VLLM_GR_TARGET_DEVICE", "").lower() == "npu" or not torch.cuda.is_available():
    pytest.skip("CUDA is required for this test.", allow_module_level=True)

from vllm.config import CacheConfig, VllmConfig
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.backends.utils import record_kv_cache_layout
from vllm.v1.core.kv_cache_utils import get_kv_cache_config_from_groups
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheGroupSpec
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.utils import allocate_kv_cache

from vllm_gr.v1.attention.backends.beam_attn_gpu import reshape_and_cache
from vllm_gr.v1.attention.backends.cuda.beam_attn import (
    CudaBeamAttentionBackend as BeamAttentionBackend,
)
from vllm_gr.v1.attention.backends.cuda.beam_attn import (
    CudaBeamAttentionImpl as BeamAttentionImpl,
)
from vllm_gr.v1.attention.backends.cuda.context import (
    CudaBeamAttentionContext as BeamAttentionContext,
)
from vllm_gr.v1.attention.backends.cuda.metadata import (
    CudaBeamAttentionMetadata as BeamAttentionMetadata,
)
from vllm_gr.v1.beam.session import BeamSearchSession

try:
    from tests.kernels.attention.cascade_beam_attn_utils import (
        GPU_CASES,
        NUM_HEADS,
        BeamAttnInputs,
        iter_beam_segments,
        prepare_inputs,
        run_cascade_beam_attention,
    )
except ImportError:
    pytest.skip(
        "beam_attn backend is not supported.",
        allow_module_level=True,
    )

try:
    from vllm.vllm_flash_attn import (
        fa_version_unsupported_reason,
        flash_attn_varlen_func,
        is_fa_version_supported,
    )
except ImportError:
    pytest.skip(
        "vllm_flash_attn is not supported.",
        allow_module_level=True,
    )

HEAD_SIZES = [128, 256]
BLOCK_SIZES = [16, 32]
DTYPES = [torch.float16, torch.bfloat16]


def run_reference_attention(inputs: BeamAttnInputs) -> torch.Tensor:
    dense_k = []
    dense_v = []
    seqlens_k = []
    seqlens_q = []

    for _, b_uncached, beam_k, beam_v in iter_beam_segments(inputs):
        dense_k.append(beam_k)
        dense_v.append(beam_v)
        seqlens_k.append(beam_k.shape[0])
        seqlens_q.append(b_uncached)

    k_tensor = torch.cat(dense_k, dim=0)
    v_tensor = torch.cat(dense_v, dim=0)

    cu_seqlens_k = (
        torch.tensor([0] + seqlens_k, dtype=torch.int32, device=inputs.query.device)
        .cumsum(dim=0)
        .to(torch.int32)
    )
    cu_seqlens_q = (
        torch.tensor([0] + seqlens_q, dtype=torch.int32, device=inputs.query.device)
        .cumsum(dim=0)
        .to(torch.int32)
    )

    output = torch.zeros_like(inputs.query)
    flash_attn_varlen_func(
        q=inputs.query[: cu_seqlens_q[-1]],
        k=k_tensor,
        v=v_tensor,
        out=output[: cu_seqlens_q[-1]],
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max(seqlens_q),
        max_seqlen_k=max(seqlens_k),
        softmax_scale=inputs.scale,
        causal=True,
        window_size=(-1, -1),
        softcap=inputs.soft_cap,
        fa_version=inputs.fa_version,
    )
    torch.accelerator.synchronize()
    return output


@pytest.mark.parametrize("batch_size", [1, 4])  # type: ignore[misc]
@pytest.mark.parametrize("beam_width", [16, 32])  # type: ignore[misc]
@pytest.mark.parametrize("seq_lens_and_common_prefix", GPU_CASES)  # type: ignore[misc]
@pytest.mark.parametrize("num_heads", NUM_HEADS)  # type: ignore[misc]
@pytest.mark.parametrize("head_size", HEAD_SIZES)  # type: ignore[misc]
@pytest.mark.parametrize("dtype", DTYPES)  # type: ignore[misc]
@pytest.mark.parametrize("block_size", BLOCK_SIZES)  # type: ignore[misc]
@pytest.mark.parametrize("soft_cap", [None, 50])  # type: ignore[misc]
@pytest.mark.parametrize("fa_version", [2, 3])  # type: ignore[misc]
@torch.inference_mode()  # type: ignore[misc]
def test_beam_cascade(
    batch_size: int,
    beam_width: int,
    seq_lens_and_common_prefix: tuple[int, int, int],
    num_heads: tuple[int, int],
    head_size: int,
    dtype: torch.dtype,
    block_size: int,
    soft_cap: float,
    fa_version: int,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for this test.")
    device = torch.device("cuda")

    if not is_fa_version_supported(fa_version):
        pytest.skip(
            f"Flash attention version {fa_version} not supported due "
            f'to: "{fa_version_unsupported_reason(fa_version)}"'
        )

    set_random_seed(0)

    num_query_heads = num_heads[0]
    num_kv_heads = num_heads[1]
    assert num_query_heads % num_kv_heads == 0
    assert num_kv_heads != 0
    q_seq_len = seq_lens_and_common_prefix[0]
    kv_seq_len = seq_lens_and_common_prefix[1]
    suffix_kv_len = seq_lens_and_common_prefix[2]
    assert suffix_kv_len > 0

    inputs = prepare_inputs(
        batch_size=batch_size,
        beam_width=beam_width,
        num_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        q_seq_len=q_seq_len,
        kv_seq_len=kv_seq_len,
        block_size=block_size,
        dtype=dtype,
        soft_cap=soft_cap,
        fa_version=fa_version,
        suffix_kv_len=suffix_kv_len,
        device=device,
    )

    # Run the regular attention.
    ref_output = run_reference_attention(inputs)
    # Run beam attention
    output = run_cascade_beam_attention(
        inputs,
        device=device,
        vllm_flash_attn_version=inputs.fa_version,
        logits_soft_cap=inputs.soft_cap,
    )
    torch.accelerator.synchronize()
    # Compare the results.
    torch.testing.assert_close(output, ref_output, atol=1e-3, rtol=1e-5)


def _native_layer_caches(
    layout: KVCacheLayout, dtype: torch.dtype, num_blocks: int
) -> dict[str, torch.Tensor]:
    """Use the engine's placement and worker allocation, with three real layers."""
    spec = FullAttentionSpec(block_size=16, num_kv_heads=2, head_size=128, dtype=dtype)
    config = VllmConfig(cache_config=CacheConfig(block_size=16))
    record_kv_cache_layout(config.cache_config, layout.name)
    group = KVCacheGroupSpec(layer_names=["layer0", "layer1", "layer2"], kv_cache_spec=spec)
    cache_config = get_kv_cache_config_from_groups(
        config, [group], available_memory=3 * num_blocks * spec.page_size_bytes
    )
    assert cache_config.num_blocks == num_blocks
    caches: dict[str, torch.Tensor] = allocate_kv_cache(cache_config, torch.device("cuda"), layout)
    return caches


def _native_impl() -> BeamAttentionImpl:
    return BeamAttentionImpl(
        num_heads=4,
        head_size=128,
        scale=128**-0.5,
        num_kv_heads=2,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
    )


@pytest.mark.parametrize("layout", BeamAttentionBackend.supported_kv_cache_layouts())  # type: ignore[misc]
@pytest.mark.parametrize("dtype", DTYPES)  # type: ignore[misc]
@torch.inference_mode()  # type: ignore[misc]
def test_native_kv_layout_cascade(layout: KVCacheLayout, dtype: torch.dtype) -> None:
    """Check native prefix writes, nonzero layer offsets and pooled suffix attention."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    set_random_seed(17)
    impl = _native_impl()
    inputs = prepare_inputs(
        batch_size=2,
        beam_width=4,
        num_heads=4,
        num_kv_heads=2,
        head_size=128,
        q_seq_len=1,
        kv_seq_len=33,
        block_size=16,
        dtype=dtype,
        suffix_kv_len=3,
        fa_version=impl.vllm_flash_attn_version,
    )
    reference = run_reference_attention(inputs)
    caches = _native_layer_caches(layout, dtype, inputs.key_cache.shape[0])
    cache = caches["layer1"]
    key_view, value_view = impl._kv_cache_views(cache)
    assert key_view.untyped_storage().data_ptr() == cache.untyped_storage().data_ptr()
    assert value_view.untyped_storage().data_ptr() == cache.untyped_storage().data_ptr()
    assert key_view.stride() == value_view.stride()
    # Include one masked token and an extra padded input row: neither may
    # overwrite a valid page. The native writer uses slot_mapping's length.
    key = inputs.key_cache.flatten(0, 1)
    value = inputs.value_cache.flatten(0, 1)
    padding = torch.full_like(key[:2], 100)
    slots = torch.cat(
        (torch.arange(key.shape[0], device="cuda"), torch.tensor([-1], device="cuda"))
    )
    scale = torch.ones((), device="cuda")
    reshape_and_cache(
        torch.cat((key, padding)),
        torch.cat((value, padding)),
        key_view,
        value_view,
        slots,
        "auto",
        scale,
        scale,
    )
    # Check the upstream logical axes independently of the GR view helper.
    torch.testing.assert_close(cache[..., :128], inputs.key_cache.transpose(1, 2))
    torch.testing.assert_close(cache[..., 128:], inputs.value_cache.transpose(1, 2))
    assert not caches["layer0"].count_nonzero()
    assert not caches["layer2"].count_nonzero()
    inputs.key_cache, inputs.value_cache = key_view, value_view
    output = run_cascade_beam_attention(
        inputs,
        device="cuda",
        vllm_flash_attn_version=impl.vllm_flash_attn_version,
        logits_soft_cap=inputs.soft_cap,
    )
    torch.testing.assert_close(output, reference, atol=1e-3, rtol=1e-5)


@pytest.mark.parametrize("layout", BeamAttentionBackend.supported_kv_cache_layouts())  # type: ignore[misc]
@pytest.mark.parametrize("dtype", DTYPES)  # type: ignore[misc]
@torch.inference_mode()  # type: ignore[misc]
def test_native_kv_layout_prefill(layout: KVCacheLayout, dtype: torch.dtype) -> None:
    """Cached-prefix prefill crosses a block boundary through the public facade."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    set_random_seed(23)
    impl = _native_impl()
    caches = _native_layer_caches(layout, dtype, 3)
    cache = caches["layer1"]
    # Logical sequence uses physical block 2 followed by block 0.
    key = torch.randn(18, 2, 128, device="cuda", dtype=dtype) * 0.1
    value = torch.randn_like(key)
    query = torch.randn(3, 4, 128, device="cuda", dtype=dtype) * 0.1
    cache[2, :, :15, :128] = key[:15].transpose(0, 1)
    cache[2, :, :15, 128:] = value[:15].transpose(0, 1)
    metadata = BeamAttentionMetadata(
        num_actual_tokens=3,
        max_query_len=3,
        query_start_loc=torch.tensor([0, 3], dtype=torch.int32, device="cuda"),
        max_seq_len=18,
        seq_lens=torch.tensor([18], dtype=torch.int32, device="cuda"),
        block_table=torch.tensor([[2, 0]], dtype=torch.int32, device="cuda"),
        slot_mapping=torch.tensor([47, 0, 1], device="cuda"),
        is_prefill_graph_exec=True,
    )
    scale = torch.ones((), device="cuda")
    layer = SimpleNamespace(_k_scale=scale, _v_scale=scale)
    output = torch.empty_like(query)
    impl.forward(layer, query, key[15:], value[15:], cache, metadata, output=output)
    reference = flash_attn_varlen_func(
        q=query,
        k=key,
        v=value,
        cu_seqlens_q=metadata.query_start_loc,
        cu_seqlens_k=torch.tensor([0, 18], dtype=torch.int32, device="cuda"),
        max_seqlen_q=3,
        max_seqlen_k=18,
        softmax_scale=impl.scale,
        causal=True,
        fa_version=impl.vllm_flash_attn_version,
    )
    torch.testing.assert_close(output, reference, atol=1e-3, rtol=1e-5)
    torch.testing.assert_close(cache[2, :, :16, :128], key[:16].transpose(0, 1))
    torch.testing.assert_close(cache[0, :, :2, :128], key[16:].transpose(0, 1))
    torch.testing.assert_close(cache[2, :, :16, 128:], value[:16].transpose(0, 1))
    torch.testing.assert_close(cache[0, :, :2, 128:], value[16:].transpose(0, 1))
    assert not caches["layer0"].count_nonzero()
    assert not caches["layer2"].count_nonzero()


@pytest.mark.parametrize("layout", BeamAttentionBackend.supported_kv_cache_layouts())  # type: ignore[misc]
@pytest.mark.parametrize("dtype", DTYPES)  # type: ignore[misc]
@torch.inference_mode()  # type: ignore[misc]
def test_native_kv_layout_incremental_pool(layout: KVCacheLayout, dtype: torch.dtype) -> None:
    """Combine a strided native prefix with the independent, nonzero suffix slot."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    set_random_seed(31)
    width, steps, prefix_len = 4, 3, 18
    impl = _native_impl()
    caches = _native_layer_caches(layout, dtype, 3)
    cache = caches["layer1"]
    prefix_k = torch.randn(prefix_len, 2, 128, device="cuda", dtype=dtype) * 0.1
    prefix_v = torch.randn_like(prefix_k) * 0.1
    for physical, start, end in ((2, 0, 16), (0, 16, 18)):
        cache[physical, :, : end - start, :128] = prefix_k[start:end].transpose(0, 1)
        cache[physical, :, : end - start, 128:] = prefix_v[start:end].transpose(0, 1)
    prefix_snapshot = cache.clone()
    context = BeamAttentionContext(
        max_batch=2,
        max_beams=width,
        num_kv_heads=2,
        max_decode_steps=steps,
        head_dim=128,
        num_layers=3,
        device=torch.device("cuda"),
        dtype=dtype,
    )
    context.registry.allocate("other", beam_width=0, prefix_len=0)
    slot = context.registry.allocate("active", beam_width=0, prefix_len=0)
    assert slot == 1
    session = BeamSearchSession("active", slot, context)
    session.begin_session(width, prefix_len)
    suffix_k = torch.randn(width, steps, 2, 128, device="cuda", dtype=dtype) * 0.1
    suffix_v = torch.randn_like(suffix_k) * 0.1
    query = torch.randn(width, 4, 128, device="cuda", dtype=dtype) * 0.1
    block_table = torch.tensor([[2, 0]], dtype=torch.int32, device="cuda")
    metadata = BeamAttentionMetadata(
        num_actual_tokens=width,
        max_query_len=width,
        query_start_loc=torch.tensor([0, width], dtype=torch.int32, device="cuda"),
        max_seq_len=prefix_len + steps,
        seq_lens=torch.tensor([prefix_len], dtype=torch.int32, device="cuda"),
        block_table=block_table,
        slot_mapping=torch.full((width,), -1, device="cuda"),
        is_beam_decode=True,
        beam_session=session,
        num_heads=4,
        num_kv_heads=2,
        prefix_indices=torch.arange(width, device="cuda"),
        num_prefix_indices=width,
        prefix_cu_seqlens_q_device=torch.tensor([0, width], dtype=torch.int32, device="cuda"),
        prefix_seqlens_kv_device=torch.tensor([prefix_len], dtype=torch.int32, device="cuda"),
        prefix_max_q_len=width,
        prefix_max_seq_len=prefix_len,
        prefix_block_table=block_table,
        suffix_cu_seqlens_q_device=torch.arange(width + 1, dtype=torch.int32, device="cuda"),
        suffix_max_q_len=1,
    )
    layer = SimpleNamespace(layer_name="model.layers.1.self_attn")
    output = torch.empty_like(query)
    for step in range(steps):
        context.decode_step_buf.fill_(step)
        metadata.suffix_cu_seqlens_k_device = metadata.suffix_cu_seqlens_q_device * (step + 1)
        impl.forward(
            layer,
            query,
            suffix_k[:, step].contiguous(),
            suffix_v[:, step].contiguous(),
            cache,
            metadata,
            output=output,
        )
        # Independent dense FP32 attention over prefix plus each beam's suffix.
        dense_k = torch.cat((prefix_k.expand(width, -1, -1, -1), suffix_k[:, : step + 1]), 1)
        dense_v = torch.cat((prefix_v.expand(width, -1, -1, -1), suffix_v[:, : step + 1]), 1)
        dense_k = dense_k.float().repeat_interleave(2, dim=2)
        dense_v = dense_v.float().repeat_interleave(2, dim=2)
        scores = torch.einsum("bhd,bthd->bht", query.float(), dense_k) * impl.scale
        reference = torch.einsum("bht,bthd->bhd", scores.softmax(-1), dense_v)
        torch.testing.assert_close(output.float(), reference, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(
            context.pools[1].unshared_key[slot, :, :, step], suffix_k[:, step]
        )
        torch.testing.assert_close(
            context.pools[1].unshared_value[slot, :, :, step], suffix_v[:, step]
        )
        torch.testing.assert_close(cache, prefix_snapshot)
    assert not caches["layer0"].count_nonzero()
    assert not caches["layer2"].count_nonzero()
    assert not context.pools[1].unshared_key[0].count_nonzero()
    session.end_session()


@pytest.mark.parametrize("graph_replay", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize("dtype", DTYPES)  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "mode,fa_version", [("packed", 2), ("short", 2), ("full", 2), ("full", 3)]
)
@pytest.mark.l2  # type: ignore[misc]
@torch.inference_mode()  # type: ignore[misc]
def test_incremental_forward_append_reorder_matches_dense(
    graph_replay: bool,
    dtype: torch.dtype,
    mode: str,
    fa_version: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Configured dispatch, cache writes and reorder agree with independent dense history."""
    from unittest.mock import Mock

    from tests.kernels.attention.cascade_beam_attn_utils import build_beam_attn_metadata
    from vllm_gr.config import GRConfig
    from vllm_gr.v1.attention.backends import beam_attn_gpu, beam_fused_decode
    from vllm_gr.v1.attention.backends.cuda import beam_decode_tiles
    from vllm_gr.v1.attention.backends.cuda.beam_decode_policy import FUSED_CONFIG
    from vllm_gr.v1.attention.backends.cuda.context import create_beam_context

    if not is_fa_version_supported(fa_version):
        pytest.skip(f"CUDA FlashAttention {fa_version} is required")
    if mode == "full" and torch.cuda.get_device_capability() not in {(8, 0), (9, 0), (12, 0)}:
        pytest.skip("fused Beam decode is not enabled for this architecture")

    fused_launch = Mock(wraps=beam_fused_decode.fused_beam_decode_attention_)
    native_prefix = Mock(wraps=beam_attn_gpu.prefix_attention)
    monkeypatch.setattr(beam_fused_decode, "fused_beam_decode_attention_", fused_launch)
    monkeypatch.setattr(beam_attn_gpu, "prefix_attention", native_prefix)
    torch.manual_seed(81)
    width, heads, kv_heads, dim, steps = 4, 8, 2, 128, 3
    config = GRConfig(
        beam_max_width=width,
        beam_max_decode_steps=steps,
        enable_short_suffix_attention=mode != "packed",
        enable_fused_beam_decode=mode == "full",
        beam_decode_policy="force_fused" if mode == "full" else "auto",
    )
    runner = SimpleNamespace(
        device=torch.device("cuda"),
        model_config=SimpleNamespace(
            get_num_kv_heads=lambda parallel: kv_heads,
            get_head_size=lambda: dim,
            get_num_layers=lambda parallel: 1,
            dtype=dtype,
        ),
        parallel_config=SimpleNamespace(),
    )
    inputs = prepare_inputs(
        1,
        width,
        heads,
        kv_heads,
        dim,
        1,
        22,
        16,
        dtype,
        suffix_kv_len=steps,
        device="cuda",
        fa_version=fa_version,
        context=create_beam_context(runner, config),
    )
    session = inputs.session
    session._state.decode_step = 0
    session.context.decode_step_buf.zero_()
    pool = session.pools[0]
    pool.unshared_key.fill_(float("nan"))
    pool.unshared_value.fill_(float("nan"))
    metadata = build_beam_attn_metadata(inputs, "cuda")
    metadata.explicit_fa_version = fa_version
    query = torch.randn_like(inputs.query)
    key = torch.randn(width, kv_heads, dim, device="cuda", dtype=dtype)
    value = torch.randn_like(key)
    output = torch.empty_like(query)
    kv_cache = torch.cat((inputs.key_cache, inputs.value_cache), dim=-1).transpose(1, 2)
    saved_prefix = kv_cache.clone()
    impl = BeamAttentionImpl(heads, dim, inputs.scale, kv_heads, None, None, "auto")
    impl.vllm_flash_attn_version = fa_version
    layer = SimpleNamespace(layer_name="model.layers.0.self_attn")

    def forward() -> None:
        impl.forward(layer, query, key, value, kv_cache, metadata, output=output)

    if graph_replay:
        capture_stream = torch.cuda.Stream()
        capture_stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(capture_stream):
            for _ in range(2):
                forward()
            # An unkeyed graph must keep one tile for future replays with new metadata.
            with monkeypatch.context() as capture:
                capture.setattr(
                    beam_decode_tiles,
                    "static_fused_config",
                    lambda *args: pytest.fail(
                        "generic capture selected a tile from transient host lengths"
                    ),
                )
                with torch.cuda.graph(graph, stream=capture_stream):
                    forward()
        torch.cuda.current_stream().wait_stream(capture_stream)

    prefix_k = inputs.key_cache[inputs.block_tables[0].long()].flatten(0, 1)[:19]
    prefix_v = inputs.value_cache[inputs.block_tables[0].long()].flatten(0, 1)[:19]
    history_k = key.new_empty(width, 0, kv_heads, dim)
    history_v = value.new_empty(width, 0, kv_heads, dim)
    parents = torch.tensor([1, 1, 3, 0], device="cuda", dtype=torch.long)
    for step in range(steps):
        assert session.decode_step == step
        query.copy_(torch.randn_like(query))
        key.copy_(torch.randn_like(key))
        value.copy_(torch.randn_like(value))
        session.context.decode_step_buf.fill_(step)
        metadata.suffix_cu_seqlens_k_device.copy_(
            torch.arange(width + 1, device="cuda", dtype=torch.int32) * (step + 1)
        )
        history_k = torch.cat((history_k, key[:, None].clone()), dim=1)
        history_v = torch.cat((history_v, value[:, None].clone()), dim=1)
        if graph_replay:
            graph.replay()
        else:
            forward()
        dense_k = torch.cat((prefix_k[None].expand(width, -1, -1, -1), history_k), dim=1)
        dense_v = torch.cat((prefix_v[None].expand(width, -1, -1, -1), history_v), dim=1)
        dense_k = dense_k.float().repeat_interleave(heads // kv_heads, dim=2)
        dense_v = dense_v.float().repeat_interleave(heads // kv_heads, dim=2)
        weights = torch.einsum("whd,wlhd->whl", query.float(), dense_k) * inputs.scale
        expected = torch.einsum("whl,wlhd->whd", weights.softmax(-1), dense_v)
        tolerance = 4e-3 if dtype == torch.bfloat16 else 5e-4
        torch.testing.assert_close(output.float(), expected, atol=tolerance, rtol=tolerance)
        if step == 0:
            # Eager calls once; graph mode runs two warm-ups and one capture.
            # Replaying the graph executes GPU work without re-entering Python.
            calls = 3 if graph_replay else 1
            assert fused_launch.call_count == (calls if mode == "full" else 0)
            if graph_replay and mode == "full":
                assert fused_launch.call_args.kwargs["config"] == FUSED_CONFIG
            assert native_prefix.call_count == (0 if mode == "full" else calls)
        if mode == "full":
            # Compare the same layer inputs, pool and resolved FA with the existing
            # optimized prefix + short-suffix path. The append writes identical KV.
            baseline = torch.empty_like(output)
            session.context.beam_decode_policy = "auto"
            session.context.enable_fused_beam_decode = False
            impl.forward(layer, query, key, value, kv_cache, metadata, output=baseline)
            session.context.enable_fused_beam_decode = True
            session.context.beam_decode_policy = "force_fused"
            torch.testing.assert_close(output, baseline, atol=tolerance * 2, rtol=tolerance * 2)
        torch.testing.assert_close(kv_cache, saved_prefix, atol=0, rtol=0)
        if step + 1 < steps:
            session.step_complete(parents)
            history_k = history_k[parents].clone()
            history_v = history_v[parents].clone()


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "reason", ["disabled", "fa4", "softcap", "batch_invariant", "prefix_bucket"]
)
def test_full_beam_decode_ineligible_uses_existing_dispatch(
    reason: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    from tests.kernels.attention.cascade_beam_attn_utils import build_beam_attn_metadata
    from vllm_gr.v1.attention.backends import beam_attn_gpu

    inputs = prepare_inputs(1, 7, 8, 2, 64, 1, 20, 16, torch.float16, suffix_kv_len=3)
    inputs.session.context.enable_short_suffix_attention = True
    inputs.session.context.enable_fused_beam_decode = reason != "disabled"
    metadata = build_beam_attn_metadata(inputs, "cuda")
    version = 4 if reason == "fa4" else 2
    metadata.explicit_fa_version = version
    metadata.prefix_length_bucket = 128 if reason == "prefix_bucket" else 0
    monkeypatch.setattr(beam_attn_gpu.envs, "VLLM_BATCH_INVARIANT", reason == "batch_invariant")
    # Stop at the first real fallback entry. This checks routing independently
    # of whether the device actually has an FA4 backend installed.
    prefix = Mock(side_effect=RuntimeError("entered prefix attention"))
    monkeypatch.setattr(beam_attn_gpu, "prefix_attention", prefix)

    def run() -> None:
        beam_attn_gpu.cascade_attention(
            torch.empty_like(inputs.query),
            inputs.query,
            inputs.key_cache,
            inputs.value_cache,
            metadata,
            (-1, -1),
            inputs.scale,
            50.0 if reason == "softcap" else 0.0,
            version,
            beam_pool=inputs.session.pools[0],
        )

    with pytest.raises(RuntimeError, match="entered prefix attention"):
        run()
    prefix.assert_called_once()

    if reason != "disabled":
        inputs.session.context.beam_decode_policy = "force_fused"
        prefix.reset_mock()
        with pytest.raises(RuntimeError, match="requires the fused kernel"):
            run()
        prefix.assert_not_called()


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "width,prefix_len,capture,expect_fused",
    [
        (128, 128, False, False),
        (128, 512, False, True),
        (256, 256, False, False),
        (128, 512, True, False),
    ],
)
@torch.inference_mode()  # type: ignore[misc]
def test_calibrated_unkeyed_cascade_dispatch(
    width: int, prefix_len: int, capture: bool, expect_fused: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    from tests.kernels.attention.cascade_beam_attn_utils import build_beam_attn_metadata
    from vllm_gr.v1.attention.backends import beam_attn_gpu, beam_fused_decode, beam_prefix_policy
    from vllm_gr.v1.attention.backends.cuda import beam_decode_tiles
    from vllm_gr.v1.attention.backends.cuda.beam_decode_policy import FUSED_CONFIG
    from vllm_gr.v1.attention.backends.cuda.beam_decode_profiles import (
        BeamDecodeCalibration,
        DecodeTimes,
        beam_decode_kv_layout,
    )

    capability = torch.cuda.get_device_capability()
    if capability not in {(8, 0), (9, 0), (12, 0)} or not is_fa_version_supported(2):
        pytest.skip("requires a supported CUDA Beam decode device with FA2")
    set_random_seed(17)
    inputs = prepare_inputs(
        1, width, 16, 8, 128, 1, prefix_len + 1, 16, torch.bfloat16, suffix_kv_len=1, fa_version=2
    )
    metadata = build_beam_attn_metadata(inputs, "cuda")
    monkeypatch.setattr(beam_decode_tiles, "static_fused_config", lambda *args: FUSED_CONFIG)
    metadata.beam_decode_calibration = BeamDecodeCalibration(
        fingerprint=beam_prefix_policy.device_fingerprint(inputs.query.device.index),
        fa_version=2,
        geometry=("torch.bfloat16", 16, 8, 128, 16),
        context=(
            metadata.prefix_max_seq_len,
            inputs.session.pools[0].unshared_key.shape[3],
            beam_decode_kv_layout(inputs.key_cache, inputs.value_cache),
        ),
        timings={
            (1, 128, 1): {
                128: DecodeTimes(100, 115, FUSED_CONFIG),
                512: DecodeTimes(150, 110, FUSED_CONFIG),
            }
        },
    )
    assert metadata.beam_decode_fa_version is None
    assert metadata.prefix_seqlens_kv_cpu == [prefix_len]
    assert metadata.incremental_suffix_kv_len == 1
    context = inputs.session.context
    context.enable_short_suffix_attention = True
    context.enable_fused_beam_decode = False

    def run() -> torch.Tensor:
        return run_cascade_beam_attention(inputs, "cuda", 2, metadata=metadata)

    # Also warms the actual FA2 + short-suffix path before graph capture.
    reference = run()
    fused = Mock(wraps=beam_fused_decode.fused_beam_decode_attention_)
    prefix = Mock(wraps=beam_attn_gpu.prefix_attention)
    monkeypatch.setattr(beam_fused_decode, "fused_beam_decode_attention_", fused)
    monkeypatch.setattr(beam_attn_gpu, "prefix_attention", prefix)
    context.enable_fused_beam_decode = True
    if capture:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = run()
        torch.cuda.current_stream().wait_stream(stream)
        output.fill_(float("nan"))
        graph.replay()
    else:
        output = run()
    if not expect_fused:
        fused.assert_not_called()
        prefix.assert_called_once()
        assert prefix.call_args.kwargs["fa_version"] == 2
        torch.testing.assert_close(output, reference, atol=0, rtol=0)
    else:
        prefix.assert_not_called()
        fused.assert_called_once()
        assert fused.call_args.kwargs["config"] == FUSED_CONFIG
        torch.testing.assert_close(output, reference, atol=2e-4, rtol=5e-3)
