# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Dense HSTU dispatch contracts for the pinned FBGEMM kernels."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backend import AttentionCGSupport, AttentionType

from tests.helpers.hstu_attention import make_attached_metadata, make_hstu_impl
from vllm_gr.v1.attention.backends.cuda import hstu_attn as cuda
from vllm_gr.v1.attention.backends.hstu_attn import (
    HSTUAttentionBackend,
    get_hstu_attention_metadata,
)

pytestmark = pytest.mark.cpu_test

_ProbeCache = set[tuple[int | None, torch.dtype, int]]


def _impl(head_size: int = 64, num_heads: int = 2) -> cuda.CudaHSTUAttentionImpl:
    return make_hstu_impl(
        cuda.CudaHSTUAttentionImpl,
        num_heads=num_heads,
        num_kv_heads=2,
        head_size=head_size,
    )


def _metadata(targets: list[int], device: torch.device) -> SimpleNamespace:
    _, metadata = make_attached_metadata([9, 9], targets, device=device)
    return metadata


def _probe_reference(q: torch.Tensor, scaling_seqlen: int) -> torch.Tensor:
    rows = q.shape[0]
    index = torch.arange(rows, device=q.device)
    allowed = index[:, None] >= index[None, :]
    allowed = allowed & (index[None, :] < rows - 1)
    allowed.fill_diagonal_(True)
    scores = torch.einsum("thd,shd->hts", q.float(), q.float())
    return torch.einsum(
        "hts,shd->thd",
        torch.nn.functional.silu(scores) * allowed[None] / scaling_seqlen,
        q.float(),
    ).to(q.dtype)


@pytest.mark.l1
class TestCudaHSTUDispatch:
    @pytest.fixture  # type: ignore[misc]
    def capability(self, monkeypatch: pytest.MonkeyPatch) -> Mock:
        get_capability = Mock(return_value=(9, 0))
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "get_device_capability", get_capability)
        return get_capability

    @pytest.fixture  # type: ignore[misc]
    def load_hstu(self, monkeypatch: pytest.MonkeyPatch) -> Mock:
        loader = Mock()
        monkeypatch.setattr(cuda, "_get_hstu_attn", loader)
        return loader

    @pytest.fixture  # type: ignore[misc]
    def skip_head_size_probe(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(cuda, "_verify_hstu_head_size", lambda *args: None)

    @pytest.fixture  # type: ignore[misc]
    def probe_cache(self, monkeypatch: pytest.MonkeyPatch) -> _ProbeCache:
        cache: _ProbeCache = set()
        monkeypatch.setattr(cuda, "_VERIFIED_HSTU_HEAD_SIZES", cache)
        return cache

    @pytest.mark.parametrize(  # type: ignore[misc]
        "major,minor,sizes",
        [
            (7, 0, ()),
            (8, 0, (32, 64, 128, 256)),
            (8, 9, (32, 64, 128, 256)),
            (9, 0, (32, 64, 128, 256)),
            (10, 0, (64, 128, 256)),
            (10, 3, (64, 128, 256)),
            (11, 0, ()),
            (12, 0, (32, 64, 128, 256)),
            (12, 1, ()),
            (13, 0, ()),
        ],
    )
    def test_selector_and_explicit_backend(
        self, capability: Mock, load_hstu: Mock, major: int, minor: int, sizes: tuple[int, ...]
    ) -> None:
        backend = cuda.CudaHSTUAttentionBackend
        # The selector supplies its own capability, independent of the current device.
        assert backend.supports_compute_capability(DeviceCapability(major, minor)) is bool(sizes)
        capability.assert_not_called()
        capability.return_value = (major, minor)
        for size in (32, 64, 96, 128, 256, 512):
            assert backend.supports_head_size(size) is (size in sizes)
            if size in sizes:
                assert _impl(size).head_size == size
            else:
                message = "head_size" if sizes else "compute capability"
                with pytest.raises(ValueError, match=message):
                    _impl(size)
        load_hstu.assert_not_called()

    def test_cpu_only_construction(
        self, monkeypatch: pytest.MonkeyPatch, capability: Mock, load_hstu: Mock
    ) -> None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        backend = cuda.CudaHSTUAttentionBackend
        assert not backend.supports_compute_capability(None)
        assert backend.supports_head_size(32)
        assert _impl(32).head_size == 32
        with pytest.raises(ValueError, match="head_size"):
            _impl(96)
        assert (
            backend.get_builder_cls().get_cudagraph_support(None, None) is AttentionCGSupport.NEVER
        )
        capability.assert_not_called()
        load_hstu.assert_not_called()

    def test_unequal_heads(self, capability: Mock, load_hstu: Mock) -> None:
        with pytest.raises(ValueError, match="equal query and KV"):
            _impl(num_heads=8)
        load_hstu.assert_not_called()

    def test_backend_contract(self) -> None:
        backend = cuda.CudaHSTUAttentionBackend
        assert backend.get_name() == "CUSTOM"
        assert backend.get_impl_cls() is cuda.CudaHSTUAttentionImpl
        assert backend.get_builder_cls() is cuda.CudaHSTUAttentionMetadataBuilder
        assert backend.get_supported_kernel_block_sizes() == [32, 64]
        assert backend.get_preferred_block_size(16) == 32
        assert backend.accept_output_buffer is True
        assert backend.supported_dtypes == [torch.float16, torch.bfloat16]
        assert backend.supports_attn_type(AttentionType.DECODER)
        assert not backend.supports_attn_type("encoder")
        assert [
            backend.supports_kv_cache_dtype(dtype)
            for dtype in (None, "auto", "float16", "bfloat16", "fp8")
        ] == [True, True, True, True, False]
        builder = backend.get_builder_cls()
        assert builder._cudagraph_support is AttentionCGSupport.NEVER
        assert builder.get_cudagraph_support(None, None) is AttentionCGSupport.NEVER

    def test_kv_connector_is_rejected(self) -> None:
        assert HSTUAttentionBackend.supports_kv_connector() is False
        backend = cuda.CudaHSTUAttentionBackend
        assert backend.supports_kv_connector() is False
        invalid_reasons = backend.validate_configuration(
            head_size=64,
            dtype=torch.float16,
            kv_cache_dtype="auto",
            block_size=32,
            use_mla=False,
            has_sink=False,
            use_sparse=False,
            use_mm_prefix=False,
            use_per_head_quant_scales=False,
            device_capability=DeviceCapability(9, 0),
            attn_type=AttentionType.DECODER,
            use_kv_connector=True,
        )
        assert invalid_reasons == ["KV connector not supported"]

    def test_explicit_backend_rejects_active_kv_transfer(
        self, monkeypatch: pytest.MonkeyPatch, load_hstu: Mock
    ) -> None:
        vllm_config = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(is_kv_transfer_instance=True),
            parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        )
        monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: vllm_config)
        with pytest.raises(ValueError, match="active KV transfer"):
            _impl()
        load_hstu.assert_not_called()

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])  # type: ignore[misc]
    @pytest.mark.parametrize("targets", [[1, 1], [1, 7]])  # type: ignore[misc]
    @pytest.mark.parametrize(  # type: ignore[misc]
        "major,size", [(8, 64), (9, 64), (10, 64), (12, 32), (12, 64), (12, 256)]
    )
    def test_forward_dispatch(
        self,
        capability: Mock,
        load_hstu: Mock,
        dtype: torch.dtype,
        targets: list[int],
        major: int,
        size: int,
        skip_head_size_probe: None,
    ) -> None:
        capability.return_value = (major, 0)
        impl = _impl(size)
        q = torch.zeros(20, 2, size, dtype=dtype)
        metadata = _metadata(targets, q.device)
        state = get_hstu_attention_metadata(metadata)
        assert state is not None
        expected_native_offsets = [0, 17, 34] if targets == [1, 1] else [0, 17, 28]
        native_offsets = metadata.query_start_loc.clone()
        assert native_offsets.tolist() == expected_native_offsets
        divisor = state.scaling_seqlen
        output = torch.empty_like(q)
        args = (torch.nn.Identity(), q, q, q, torch.empty(0), metadata, output)
        # Exercise the registered custom op and record the arguments at the FBGEMM boundary.
        kernel = load_hstu.return_value
        kernel.return_value = torch.ones_like(q)
        assert impl.forward(*args) is output
        expected = kernel.return_value
        if major == 10 and divisor != state.max_seq_len:
            expected = expected * (state.max_seq_len / divisor)
        torch.testing.assert_close(output, expected)
        kernel.assert_called_once()
        kwargs = kernel.call_args.kwargs
        assert kwargs["max_seqlen_q"] == kwargs["max_seqlen_k"] == 10
        assert kwargs["scaling_seqlen"] == divisor
        assert kwargs["cu_seqlens_q"].tolist() == kwargs["cu_seqlens_k"].tolist() == [0, 10, 20]
        assert metadata.query_start_loc.tolist() == native_offsets.tolist()
        assert kwargs["num_targets"].tolist() == targets
        assert kwargs["q"].dtype == dtype
        assert kwargs["alpha"] == pytest.approx(impl.scale)
        assert kwargs["num_contexts"] is None
        assert kwargs["target_group_size"] == 1
        assert kwargs["window_size"] == (-1, 0)
        assert kwargs["rab"] is None and kwargs["has_drab"] is False
        assert kwargs["seqused_q"] is None and kwargs["seqused_k"] is None

    def test_missing_hstu_metadata(self, capability: Mock, load_hstu: Mock) -> None:
        impl = _impl()
        q = torch.zeros(20, 2, 64, dtype=torch.float16)
        layer = torch.nn.Identity()
        cache = torch.empty(0)
        output = torch.empty_like(q)
        with pytest.raises(RuntimeError, match="metadata is missing"):
            impl.forward(layer, q, q, q, cache, SimpleNamespace(), output)
        load_hstu.assert_not_called()

    @pytest.mark.parametrize(  # type: ignore[misc]
        ("q_rows", "k_rows", "v_rows"),
        [
            (19, 20, 20),
            (20, 19, 20),
            (20, 20, 19),
        ],
    )
    def test_invalid_packed_inputs(
        self,
        capability: Mock,
        load_hstu: Mock,
        q_rows: int,
        k_rows: int,
        v_rows: int,
    ) -> None:
        impl = _impl()
        metadata = _metadata([1, 7], torch.device("cpu"))
        query = torch.zeros(q_rows, 2, 64, dtype=torch.float16)
        key = torch.zeros(k_rows, 2, 64, dtype=torch.float16)
        value = torch.zeros(v_rows, 2, 64, dtype=torch.float16)
        output = torch.empty_like(query)
        with pytest.raises(ValueError, match="packed_tokens 20"):
            impl.forward(torch.nn.Identity(), query, key, value, torch.empty(0), metadata, output)
        load_hstu.assert_not_called()

    def test_sm100_rescaling_uses_execution_device(
        self,
        capability: Mock,
        load_hstu: Mock,
        skip_head_size_probe: None,
    ) -> None:
        capability.return_value = (9, 0)
        impl = _impl(64)
        capability.return_value = (10, 0)
        q = torch.zeros(20, 2, 64, dtype=torch.float16)
        metadata = _metadata([1, 7], q.device)
        state = get_hstu_attention_metadata(metadata)
        assert state is not None
        output = torch.empty_like(q)
        kernel = load_hstu.return_value
        kernel.return_value = torch.ones_like(q)
        assert (
            impl.forward(torch.nn.Identity(), q, q, q, torch.empty(0), metadata, output) is output
        )
        torch.testing.assert_close(
            output, kernel.return_value * (state.max_seq_len / state.scaling_seqlen)
        )
        kernel.assert_called_once()

        capability.return_value = (10, 0)
        impl = _impl(64)
        capability.return_value = (12, 0)
        kernel.reset_mock()
        output = torch.empty_like(q)
        assert (
            impl.forward(torch.nn.Identity(), q, q, q, torch.empty(0), metadata, output) is output
        )
        torch.testing.assert_close(output, kernel.return_value)
        kernel.assert_called_once()

    def test_sm100_rescaling_for_mixed_candidate_counts(
        self,
        capability: Mock,
        load_hstu: Mock,
        skip_head_size_probe: None,
    ) -> None:
        state, metadata = make_attached_metadata([11, 11], [1, 10], device=torch.device("cpu"))
        assert state.max_seq_len == 12
        assert state.scaling_seqlen == 21
        capability.return_value = (10, 0)
        impl = _impl(64)
        q = torch.zeros(state.packed_tokens, 2, 64, dtype=torch.float16)
        output = torch.empty_like(q)
        kernel = load_hstu.return_value
        kernel.return_value = torch.ones_like(q)
        assert (
            impl.forward(torch.nn.Identity(), q, q, q, torch.empty(0), metadata, output) is output
        )
        torch.testing.assert_close(output, kernel.return_value * (12 / 21))
        kernel.assert_called_once()
        assert kernel.call_args.kwargs["max_seqlen_q"] == 12
        assert kernel.call_args.kwargs["scaling_seqlen"] == 21

    def test_head_size_probe_rejects_compiled_out_size(
        self, capability: Mock, load_hstu: Mock, probe_cache: _ProbeCache
    ) -> None:
        capability.return_value = (8, 9)
        kernel = load_hstu.return_value
        kernel.side_effect = lambda **kwargs: (
            _probe_reference(kwargs["q"], kwargs["scaling_seqlen"])
            if kwargs["q"].shape[-1] == 128
            else torch.zeros_like(kwargs["q"])
        )

        q = torch.zeros(20, 2, 128, dtype=torch.float16)
        metadata = _metadata([1, 7], q.device)
        output = torch.empty_like(q)
        _impl(128).forward(torch.nn.Identity(), q, q, q, torch.empty(0), metadata, output)

        q = torch.zeros(20, 2, 256, dtype=torch.float16)
        metadata = _metadata([1, 7], q.device)
        with pytest.raises(RuntimeError, match="does not support head_size=256"):
            _impl(256).forward(
                torch.nn.Identity(), q, q, q, torch.empty(0), metadata, torch.empty_like(q)
            )
        assert (None, torch.float16, 256) not in probe_cache

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])  # type: ignore[misc]
    @pytest.mark.parametrize("head_size", [32, 64, 128, 256])  # type: ignore[misc]
    def test_head_size_probe_accepts_nonzero_reference(
        self,
        load_hstu: Mock,
        probe_cache: _ProbeCache,
        dtype: torch.dtype,
        head_size: int,
    ) -> None:
        kernel = load_hstu.return_value
        kernel.side_effect = lambda **kwargs: _probe_reference(
            kwargs["q"], kwargs["scaling_seqlen"]
        )
        cuda._verify_hstu_head_size(torch.device("cpu"), dtype, head_size)

        assert (None, dtype, head_size) in probe_cache
        kernel.assert_called_once()
        assert bool(kernel.call_args.kwargs["q"].abs().max())

    def test_head_size_probe_is_cached(self, load_hstu: Mock, probe_cache: _ProbeCache) -> None:
        kernel = load_hstu.return_value
        kernel.side_effect = lambda **kwargs: _probe_reference(
            kwargs["q"], kwargs["scaling_seqlen"]
        )
        device = torch.device("cpu")
        cuda._verify_hstu_head_size(device, torch.float16, 128)
        cuda._verify_hstu_head_size(device, torch.float16, 128)
        kernel.assert_called_once()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")  # type: ignore[misc]
@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.gpu_test  # type: ignore[misc]
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])  # type: ignore[misc]
@pytest.mark.parametrize("targets", [[1, 1], [1, 7]])  # type: ignore[misc]
@pytest.mark.parametrize("head_size", [32, 64, 128, 256])  # type: ignore[misc]
def test_cuda_hstu_normalization(dtype: torch.dtype, targets: list[int], head_size: int) -> None:
    pytest.importorskip("hstu", reason="requires the standalone FBGEMM HSTU extension")
    if not cuda.CudaHSTUAttentionBackend.supports_compute_capability(
        DeviceCapability(*torch.cuda.get_device_capability())
    ):
        pytest.skip("requires a supported CUDA compute capability")
    if not cuda.CudaHSTUAttentionBackend.supports_head_size(head_size):
        pytest.skip(f"head_size={head_size} is not supported on this CUDA capability")
    impl = _impl(head_size=head_size)
    q = torch.full((20, 2, head_size), 0.5, dtype=dtype, device="cuda")
    k = q.clone()
    v = torch.zeros_like(q)
    # Every query sees its first prefix token. Only that token contributes to the sum.
    v[0] = 1
    v[10] = 2
    metadata = _metadata(targets, q.device)
    state = get_hstu_attention_metadata(metadata)
    assert state is not None
    divisor = state.scaling_seqlen
    output = torch.empty_like(q)
    args = (torch.nn.Identity(), q, k, v, q.new_empty(0), metadata, output)
    try:
        impl.forward(*args)
    except RuntimeError as exc:
        if "does not support head_size" in str(exc):
            pytest.skip(f"HSTU build does not provide head_size={head_size} for {dtype}")
        raise
    score = (q.float() * k.float()).sum(dim=-1, keepdim=True) * impl.scale
    prefix = v[::10].float().repeat_interleave(10, dim=0)
    expected = torch.nn.functional.silu(score) * prefix / divisor
    torch.testing.assert_close(output, expected.to(dtype), rtol=0.02, atol=0)
