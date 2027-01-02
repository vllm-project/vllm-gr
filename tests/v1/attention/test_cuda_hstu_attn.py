# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Dense HSTU dispatch contracts for the pinned FBGEMM kernels."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest
import torch
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backend import AttentionCGSupport, AttentionType

from tests.helpers.hstu_attention import (
    _HSTU_HEAD_SIZES,
    _declared_hstu_built_head_sizes,
    _hstu_build_skip_reason,
    _hstu_dtype_runtime_skip_reason,
    _hstu_dtype_skip_reason,
    make_attached_metadata,
    make_hstu_impl,
)
from vllm_gr.v1.attention.backends.cuda import hstu_attn as cuda
from vllm_gr.v1.attention.backends.hstu_attn import (
    HSTUAttentionBackend,
    attach_hstu_attention_metadata,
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
        monkeypatch.setattr(cuda, "_verify_hstu_head_size", lambda *args, **kwargs: None)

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
        for size in (32, 64, 96, 128, 256, 512):
            assert backend.supports_head_size(size) is (size in (32, 64, 128, 256))
        capability.assert_not_called()
        if sizes:
            for dtype in (torch.float16, torch.bfloat16):
                for size in (32, 64, 128, 256):
                    reason = backend.supports_combination(
                        size,
                        dtype,
                        "auto",
                        32,
                        False,
                        False,
                        False,
                        False,
                        DeviceCapability(major, minor),
                    )
                    assert (reason is None) is (size in sizes)
        capability.assert_not_called()
        capability.return_value = (major, minor)
        for size in (32, 64, 96, 128, 256, 512):
            if size in sizes:
                assert _impl(size).head_size == size
            else:
                message = "head_size" if sizes else "compute capability"
                with pytest.raises(ValueError, match=message):
                    _impl(size)
        load_hstu.assert_not_called()

    @pytest.mark.parametrize(  # type: ignore[misc]
        ("current_capability", "requested_capability", "expected"),
        [
            (
                (9, 0),
                DeviceCapability(10, 0),
                ["head_size 32 is not supported on compute capability 10.0"],
            ),
            ((10, 0), DeviceCapability(9, 0), []),
        ],
    )
    def test_validate_configuration_uses_requested_device(
        self,
        capability: Mock,
        current_capability: tuple[int, int],
        requested_capability: DeviceCapability,
        expected: list[str],
    ) -> None:
        capability.return_value = current_capability
        invalid_reasons = cuda.CudaHSTUAttentionBackend.validate_configuration(
            head_size=32,
            dtype=torch.float16,
            kv_cache_dtype="auto",
            block_size=32,
            use_mla=False,
            has_sink=False,
            use_sparse=False,
            use_mm_prefix=False,
            use_per_head_quant_scales=False,
            device_capability=requested_capability,
            attn_type=AttentionType.DECODER,
        )
        assert invalid_reasons == expected

    @pytest.mark.parametrize(  # type: ignore[misc]
        ("current_capability", "target_capability", "supported"),
        [
            ((10, 0), (9, 0), True),
            ((9, 0), (10, 0), False),
        ],
    )
    def test_explicit_construction_uses_default_device(
        self,
        capability: Mock,
        current_capability: tuple[int, int],
        target_capability: tuple[int, int],
        supported: bool,
    ) -> None:
        def get_capability(device: torch.device | None = None) -> tuple[int, int]:
            if device is None:
                return current_capability
            assert device.type == "cuda" and device.index == 1
            return target_capability

        capability.side_effect = get_capability
        invalid_reasons = cuda.CudaHSTUAttentionBackend.validate_configuration(
            head_size=32,
            dtype=torch.float16,
            kv_cache_dtype="auto",
            block_size=32,
            use_mla=False,
            has_sink=False,
            use_sparse=False,
            use_mm_prefix=False,
            use_per_head_quant_scales=False,
            device_capability=DeviceCapability(*target_capability),
            attn_type=AttentionType.DECODER,
        )
        assert (invalid_reasons == []) is supported
        with torch.device("cuda:1"):
            if supported:
                assert _impl(32).head_size == 32
            else:
                with pytest.raises(ValueError, match="head_size"):
                    _impl(32)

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

    def test_kv_connector_is_rejected(self, capability: Mock) -> None:
        capability.return_value = (9, 0)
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
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        capability.return_value = (major, 0)
        monkeypatch.setattr(cuda, "_cuda_capability", lambda device=None: capability.return_value)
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
        torch.testing.assert_close(output, kernel.return_value)
        kernel.assert_called_once()
        kwargs = kernel.call_args.kwargs
        expected_max_seqlen = divisor if major == 10 and divisor != state.max_seq_len else 10
        assert kwargs["max_seqlen_q"] == kwargs["max_seqlen_k"] == expected_max_seqlen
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

    @pytest.mark.parametrize(  # type: ignore[misc]
        "offending",
        ["key", "value", "query_start_loc", "cu_seqlens_q", "num_targets"],
    )
    def test_rejects_cross_device_inputs_before_dispatch(
        self,
        capability: Mock,
        load_hstu: Mock,
        skip_head_size_probe: None,
        offending: str,
    ) -> None:
        state, metadata = make_attached_metadata([9, 9], [1, 7], device=torch.device("cpu"))
        impl = _impl(64)
        query = torch.zeros(state.packed_tokens, 2, 64, dtype=torch.float16)
        key = query
        value = query
        if offending == "key":
            key = query.to("meta")
        elif offending == "value":
            value = query.to("meta")
        else:
            state = replace(state, **{offending: getattr(state, offending).to("meta")})
            attach_hstu_attention_metadata(metadata, state)
        output = torch.empty_like(query)
        with pytest.raises(ValueError, match="device"):
            impl.forward(torch.nn.Identity(), query, key, value, torch.empty(0), metadata, output)
        load_hstu.assert_not_called()

    def test_sm100_normalization_uses_execution_device(
        self,
        capability: Mock,
        load_hstu: Mock,
        skip_head_size_probe: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        capability.return_value = (9, 0)
        monkeypatch.setattr(cuda, "_cuda_capability", lambda device=None: capability.return_value)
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
        torch.testing.assert_close(output, kernel.return_value)
        kernel.assert_called_once()
        assert kernel.call_args.kwargs["max_seqlen_q"] == state.scaling_seqlen
        assert kernel.call_args.kwargs["max_seqlen_k"] == state.scaling_seqlen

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
        assert kernel.call_args.kwargs["max_seqlen_q"] == state.max_seq_len

    def test_sm100_normalization_for_mixed_candidate_counts(
        self,
        capability: Mock,
        load_hstu: Mock,
        skip_head_size_probe: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        state, metadata = make_attached_metadata([11, 11], [1, 10], device=torch.device("cpu"))
        monkeypatch.setattr(cuda, "_cuda_capability", lambda device=None: capability.return_value)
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
        torch.testing.assert_close(output, kernel.return_value)
        kernel.assert_called_once()
        assert kernel.call_args.kwargs["max_seqlen_q"] == state.scaling_seqlen
        assert kernel.call_args.kwargs["max_seqlen_k"] == state.scaling_seqlen
        assert kernel.call_args.kwargs["scaling_seqlen"] == 21

    def test_forward_uses_query_device_capability(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capability: Mock,
        skip_head_size_probe: None,
    ) -> None:
        active_device: list[int | None] = [0]
        capability_queries: list[tuple[torch.device | None, int | None]] = []

        def get_capability(device: torch.device | None = None) -> tuple[int, int]:
            index = active_device[0] if device is None else device.index
            capability_queries.append((device, active_device[0]))
            return (10, 0) if index == 1 else (9, 0)

        @contextmanager
        def track_device_index(index: int | None) -> Iterator[None]:
            previous = active_device[0]
            active_device[0] = index
            try:
                yield
            finally:
                active_device[0] = previous

        capability.side_effect = get_capability
        monkeypatch.setattr(torch.accelerator, "device_index", track_device_index)

        state, metadata = make_attached_metadata([9, 9], [1, 7], device=torch.device("cpu"))
        assert state.max_seq_len == 10
        assert state.scaling_seqlen == 16
        impl = _impl(64)
        query = cast(
            Any,
            SimpleNamespace(
                shape=(state.packed_tokens, 2, 64),
                dtype=torch.float16,
                device=torch.device("cuda", 1),
            ),
        )
        output = torch.empty(state.packed_tokens, 2, 64, dtype=torch.float16)
        device_marker = cast(Any, SimpleNamespace(device=query.device))
        state = replace(
            state,
            query_start_loc=device_marker,
            cu_seqlens_q=device_marker,
            num_targets=device_marker,
        )
        attach_hstu_attention_metadata(metadata, state)
        kernel_arguments: list[tuple[Any, ...]] = []

        def fake_hstu_attn_forward(*args: Any, **kwargs: Any) -> torch.Tensor:
            del kwargs
            assert active_device[0] == 1
            kernel_arguments.append(args)
            return torch.ones_like(output)

        monkeypatch.setattr(cuda, "hstu_attn_forward", fake_hstu_attn_forward)
        assert (
            impl.forward(torch.nn.Identity(), query, query, query, torch.empty(0), metadata, output)
            is output
        )
        assert active_device[0] == 0
        assert (query.device, 1) in capability_queries
        assert len(kernel_arguments) == 1
        assert kernel_arguments[0][5:7] == (state.scaling_seqlen, state.scaling_seqlen)
        torch.testing.assert_close(output, torch.ones_like(output))

    def test_forward_rejects_head_size_unsupported_on_execution_device(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capability: Mock,
        load_hstu: Mock,
    ) -> None:
        active_device: list[int | None] = [0]

        def get_capability(device: torch.device | None = None) -> tuple[int, int]:
            index = active_device[0] if device is None else device.index
            return (10, 0) if index == 1 else (9, 0)

        @contextmanager
        def track_device_index(index: int | None) -> Iterator[None]:
            previous = active_device[0]
            active_device[0] = index
            try:
                yield
            finally:
                active_device[0] = previous

        capability.side_effect = get_capability
        monkeypatch.setattr(torch.accelerator, "device_index", track_device_index)

        state, metadata = make_attached_metadata([9, 9], [1, 7], device=torch.device("cpu"))
        impl = _impl(32)
        query = cast(
            Any,
            SimpleNamespace(
                shape=(state.packed_tokens, 2, 32),
                dtype=torch.float16,
                device=torch.device("cuda", 1),
            ),
        )
        output = torch.empty(state.packed_tokens, 2, 32, dtype=torch.float16)
        device_marker = cast(Any, SimpleNamespace(device=query.device))
        state = replace(
            state,
            query_start_loc=device_marker,
            cu_seqlens_q=device_marker,
            num_targets=device_marker,
        )
        attach_hstu_attention_metadata(metadata, state)

        def unexpected_probe(*args: Any, **kwargs: Any) -> None:
            del args, kwargs
            pytest.fail("head-size probe must not run after execution-device validation fails")

        monkeypatch.setattr(cuda, "_verify_hstu_head_size", unexpected_probe)
        with pytest.raises(ValueError, match="head_size"):
            impl.forward(torch.nn.Identity(), query, query, query, torch.empty(0), metadata, output)
        load_hstu.assert_not_called()
        assert active_device[0] == 0

    def test_sm100_normalization_applies_before_fp16_cast(
        self,
        capability: Mock,
        load_hstu: Mock,
        skip_head_size_probe: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        capability.return_value = (10, 0)
        monkeypatch.setattr(cuda, "_cuda_capability", lambda device=None: capability.return_value)
        state, metadata = make_attached_metadata([9, 9], [1, 7], device=torch.device("cpu"))
        assert state.max_seq_len == 10
        assert state.scaling_seqlen == 16
        impl = _impl(64)
        assert impl.scale == 0.125
        q = torch.full((state.packed_tokens, 2, 64), 8.0, dtype=torch.float16)
        v = torch.full_like(q, 160.0)
        output = torch.empty_like(q)
        kernel = load_hstu.return_value

        def sm100_cast_order(**kwargs: Any) -> torch.Tensor:
            # Model the SM100 epilogue: divide the FP32 accumulator by
            # max_seqlen_q, then cast to the output dtype. 819200 is the
            # pre-division accumulator for Q=K=8, V=160 and 10 visible keys.
            accumulator = torch.full(q.shape, 819200.0, dtype=torch.float32)
            return accumulator.div(kwargs["max_seqlen_q"]).to(kwargs["q"].dtype)

        kernel.side_effect = sm100_cast_order
        assert (
            impl.forward(torch.nn.Identity(), q, q, v, torch.empty(0), metadata, output) is output
        )
        kernel.assert_called_once()
        assert kernel.call_args.kwargs["max_seqlen_q"] == state.scaling_seqlen
        assert kernel.call_args.kwargs["max_seqlen_k"] == state.scaling_seqlen
        assert kernel.call_args.kwargs["alpha"] == pytest.approx(0.125)
        assert bool(torch.isfinite(output).all())
        torch.testing.assert_close(output, torch.full_like(output, 51200.0))

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])  # type: ignore[misc]
    @pytest.mark.parametrize("fault", ["zeros", "10pct_high"])  # type: ignore[misc]
    def test_head_size_probe_rejects_compiled_out_size(
        self,
        capability: Mock,
        load_hstu: Mock,
        probe_cache: _ProbeCache,
        dtype: torch.dtype,
        fault: str,
    ) -> None:
        capability.return_value = (8, 9)
        kernel = load_hstu.return_value

        def run_kernel(**kwargs: Any) -> torch.Tensor:
            if kwargs["q"].shape[-1] == 128:
                return _probe_reference(kwargs["q"], kwargs["scaling_seqlen"])
            if fault == "zeros":
                return torch.zeros_like(kwargs["q"])
            return _probe_reference(kwargs["q"], kwargs["scaling_seqlen"]) * 1.1

        kernel.side_effect = run_kernel
        q = torch.zeros(20, 2, 128, dtype=dtype)
        metadata = _metadata([1, 7], q.device)
        output = torch.empty_like(q)
        _impl(128).forward(torch.nn.Identity(), q, q, q, torch.empty(0), metadata, output)

        q = torch.zeros(20, 2, 256, dtype=dtype)
        metadata = _metadata([1, 7], q.device)
        with pytest.raises(RuntimeError, match="does not support head_size=256"):
            _impl(256).forward(
                torch.nn.Identity(), q, q, q, torch.empty(0), metadata, torch.empty_like(q)
            )
        assert (None, dtype, 256) not in probe_cache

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

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])  # type: ignore[misc]
    def test_head_size_probe_stays_fp32_under_autocast(
        self,
        load_hstu: Mock,
        probe_cache: _ProbeCache,
        dtype: torch.dtype,
    ) -> None:
        expected = _probe_reference(torch.ones(5, 2, 128, dtype=dtype), 5)
        kernel = load_hstu.return_value
        kernel.return_value = expected
        with torch.autocast(device_type="cpu", dtype=dtype):
            cuda._verify_hstu_head_size(torch.device("cpu"), dtype, 128)

        assert (None, dtype, 128) in probe_cache
        kernel.assert_called_once()

    def test_cuda_capability_returns_none_for_cpu_device(self, capability: Mock) -> None:
        capability.return_value = (8, 0)
        assert cuda._cuda_capability(torch.device("cpu")) is None
        capability.assert_not_called()
        assert cuda._cuda_capability() == (8, 0)
        capability.assert_called_once_with(None)

    def test_head_size_probe_treats_cpu_device_as_unknown_capability(
        self, capability: Mock, load_hstu: Mock, probe_cache: _ProbeCache
    ) -> None:
        def get_capability(device: torch.device | None = None) -> tuple[int, int]:
            if device is not None and device.type != "cuda":
                raise ValueError(f"Expected a cuda device, but got: {device}")
            return (8, 0)

        capability.side_effect = get_capability
        kernel = load_hstu.return_value
        kernel.side_effect = lambda **kwargs: _probe_reference(
            kwargs["q"], kwargs["scaling_seqlen"]
        )
        cuda._verify_hstu_head_size(torch.device("cpu"), torch.float16, 128)

        assert (None, torch.float16, 128) in probe_cache
        kernel.assert_called_once()
        capability.assert_not_called()

    def test_sm100_head_size_probe_uses_normalization_bound(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capability: Mock,
        load_hstu: Mock,
        probe_cache: _ProbeCache,
    ) -> None:
        capability.return_value = (10, 0)
        state, _ = make_attached_metadata([9, 9], [1, 7], device=torch.device("cpu"))
        assert state.max_seq_len == 10
        assert state.scaling_seqlen == 16
        assert cuda._hstu_max_seqlen((9, 0), state) == state.max_seq_len
        assert cuda._hstu_max_seqlen((10, 0), state) == state.scaling_seqlen
        # Make the two bounds differ so this test fails if the SM100 probe
        # still passes max_seq_len instead of the scaling divisor.
        monkeypatch.setattr(cuda, "build_hstu_attention_metadata", lambda *args, **kwargs: state)

        kernel = load_hstu.return_value
        kernel.side_effect = lambda **kwargs: _probe_reference(kwargs["q"], kwargs["max_seqlen_q"])
        cuda._verify_hstu_head_size(torch.device("cpu"), torch.float16, 64, capability=(10, 0))

        assert (None, torch.float16, 64) in probe_cache
        kernel.assert_called_once()
        probe_kwargs = kernel.call_args.kwargs
        assert (
            probe_kwargs["max_seqlen_q"]
            == probe_kwargs["max_seqlen_k"]
            == probe_kwargs["scaling_seqlen"]
        )

    def test_head_size_probe_is_cached(self, load_hstu: Mock, probe_cache: _ProbeCache) -> None:
        kernel = load_hstu.return_value
        kernel.side_effect = lambda **kwargs: _probe_reference(
            kwargs["q"], kwargs["scaling_seqlen"]
        )
        device = torch.device("cpu")
        cuda._verify_hstu_head_size(device, torch.float16, 128)
        cuda._verify_hstu_head_size(device, torch.float16, 128)
        kernel.assert_called_once()

    def test_declared_hstu_built_head_sizes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for size in _HSTU_HEAD_SIZES:
            monkeypatch.delenv(f"HSTU_DISABLE_HDIM{size}", raising=False)
        monkeypatch.delenv("HSTU_BUILT_HEAD_SIZES", raising=False)
        assert _declared_hstu_built_head_sizes() is None

        monkeypatch.setenv("HSTU_BUILT_HEAD_SIZES", "128, 256")
        assert _declared_hstu_built_head_sizes() == frozenset({128, 256})
        monkeypatch.setenv("HSTU_DISABLE_HDIM128", "TRUE")
        assert _declared_hstu_built_head_sizes() == frozenset({128, 256})

        monkeypatch.delenv("HSTU_DISABLE_HDIM128", raising=False)
        monkeypatch.setenv("HSTU_BUILT_HEAD_SIZES", "")
        monkeypatch.setenv("HSTU_DISABLE_HDIM32", "TRUE")
        assert _declared_hstu_built_head_sizes() == frozenset({64, 128, 256})

    def test_built_head_size_skip_requires_declaration(self) -> None:
        # Unknown builds may not hide a numerical failure in any size.
        for head_size in _HSTU_HEAD_SIZES:
            assert _hstu_build_skip_reason(head_size, None) is None
        assert _hstu_build_skip_reason(128, frozenset({128})) is None
        assert _hstu_build_skip_reason(32, frozenset({128})) == (
            "head_size=32 is not compiled into this HSTU build (available: [128])"
        )

    def test_sm100_ignores_cpp_head_size_flags(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for size in _HSTU_HEAD_SIZES:
            monkeypatch.delenv(f"HSTU_DISABLE_HDIM{size}", raising=False)
        monkeypatch.delenv("HSTU_BUILT_HEAD_SIZES", raising=False)
        monkeypatch.setenv("HSTU_DISABLE_HDIM128", "TRUE")
        assert _declared_hstu_built_head_sizes((9, 0)) == frozenset({32, 64, 256})
        assert _declared_hstu_built_head_sizes((10, 0)) is None
        assert _hstu_build_skip_reason(128, _declared_hstu_built_head_sizes((9, 0))) is not None
        assert _hstu_build_skip_reason(128, _declared_hstu_built_head_sizes((10, 0))) is None
        monkeypatch.setenv("HSTU_BUILT_HEAD_SIZES", "64, 128")
        assert _declared_hstu_built_head_sizes((10, 0)) == frozenset({64, 128})

    def test_all_disabled_head_sizes_are_skipped(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("HSTU_BUILT_HEAD_SIZES", raising=False)
        for size in _HSTU_HEAD_SIZES:
            monkeypatch.setenv(f"HSTU_DISABLE_HDIM{size}", "TRUE")
        assert _declared_hstu_built_head_sizes((9, 0)) == frozenset()
        assert _declared_hstu_built_head_sizes((10, 0)) is None
        for size in _HSTU_HEAD_SIZES:
            assert (
                _hstu_build_skip_reason(size, _declared_hstu_built_head_sizes((9, 0))) is not None
            )

    def test_hstu_dtype_skip_flags(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for flag in ("HSTU_DISABLE_FP16", "HSTU_DISABLE_BF16"):
            monkeypatch.delenv(flag, raising=False)
        assert _hstu_dtype_skip_reason(torch.float16, (9, 0)) is None
        assert _hstu_dtype_skip_reason(torch.bfloat16, (9, 0)) is None
        monkeypatch.setenv("HSTU_DISABLE_FP16", "TRUE")
        assert _hstu_dtype_skip_reason(torch.bfloat16, (9, 0)) is None
        assert _hstu_dtype_skip_reason(torch.float16, (9, 0)) is not None
        assert _hstu_dtype_skip_reason(torch.float16, (10, 0)) is None
        monkeypatch.setenv("HSTU_DISABLE_BF16", "TRUE")
        assert _hstu_dtype_skip_reason(torch.bfloat16, (9, 0)) is not None
        assert _hstu_dtype_skip_reason(torch.bfloat16, (10, 0)) is None

    def test_undeclared_fp16_build_error_is_skipped(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("HSTU_DISABLE_FP16", raising=False)
        error = RuntimeError("This hstu attention build does not support fp16.")
        assert _hstu_dtype_runtime_skip_reason(torch.float16, (9, 0), error) == str(error)
        assert _hstu_dtype_runtime_skip_reason(torch.bfloat16, (9, 0), error) is None
        assert _hstu_dtype_runtime_skip_reason(torch.float16, (10, 0), error) is None
        assert (
            _hstu_dtype_runtime_skip_reason(
                torch.float16, (9, 0), RuntimeError("its numerical probe failed")
            )
            is None
        )
        assert (
            _hstu_dtype_runtime_skip_reason(torch.float16, (9, 0), RuntimeError("other error"))
            is None
        )
        monkeypatch.setenv("HSTU_DISABLE_FP16", "FALSE")
        assert _hstu_dtype_runtime_skip_reason(torch.float16, (9, 0), error) is None
        monkeypatch.delenv("HSTU_DISABLE_FP16", raising=False)
        assert (
            _hstu_dtype_runtime_skip_reason(
                torch.float16, (9, 0), RuntimeError("prefix " + str(error))
            )
            is None
        )
        assert (
            _hstu_dtype_runtime_skip_reason(
                torch.float16, (9, 0), RuntimeError(str(error) + " suffix")
            )
            is None
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")  # type: ignore[misc]
@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.gpu_test  # type: ignore[misc]
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])  # type: ignore[misc]
@pytest.mark.parametrize("targets", [[1, 1], [1, 7]])  # type: ignore[misc]
@pytest.mark.parametrize("head_size", [32, 64, 128, 256])  # type: ignore[misc]
def test_cuda_hstu_normalization(dtype: torch.dtype, targets: list[int], head_size: int) -> None:
    pytest.importorskip("hstu", reason="requires the standalone FBGEMM HSTU extension")
    compute_capability = DeviceCapability(*torch.cuda.get_device_capability())
    if not cuda.CudaHSTUAttentionBackend.supports_compute_capability(compute_capability):
        pytest.skip("requires a supported CUDA compute capability")
    if (
        cuda.CudaHSTUAttentionBackend.supports_combination(
            head_size, dtype, "auto", 32, False, False, False, False, compute_capability
        )
        is not None
    ):
        pytest.skip(f"head_size={head_size} is not supported on this CUDA capability")
    capability = (compute_capability.major, compute_capability.minor)
    skip_reason = _hstu_dtype_skip_reason(dtype, capability)
    if skip_reason is not None:
        pytest.skip(skip_reason)
    skip_reason = _hstu_build_skip_reason(head_size, _declared_hstu_built_head_sizes(capability))
    if skip_reason is not None:
        pytest.skip(skip_reason)
    impl = _impl(head_size=head_size)
    q = torch.full((20, 2, head_size), 0.5, dtype=dtype, device="cuda")
    k = q.clone()
    v = torch.zeros_like(q)
    # Every query sees its first prefix token. Only that token contributes to the sum.
    v[0] = 1
    v[10] = 2
    if targets == [1, 7]:
        # Row 13 is the second request's first target; rows 14-19 must not see it.
        v[13] = 4
    metadata = _metadata(targets, q.device)
    state = get_hstu_attention_metadata(metadata)
    assert state is not None
    divisor = state.scaling_seqlen
    output = torch.empty_like(q)
    args = (torch.nn.Identity(), q, k, v, q.new_empty(0), metadata, output)
    # Do not treat a failed numerical probe as an unsupported head size: that
    # would hide the numerical regressions this test exists to catch.
    try:
        impl.forward(*args)
    except RuntimeError as exc:
        skip_reason = _hstu_dtype_runtime_skip_reason(dtype, capability, exc)
        if skip_reason is None:
            raise
        pytest.skip(skip_reason)
    score = (q.float() * k.float()).sum(dim=-1, keepdim=True) * impl.scale
    prefix = v[::10].float().repeat_interleave(10, dim=0)
    if targets == [1, 7]:
        prefix[13] += 4
    expected = torch.nn.functional.silu(score) * prefix / divisor
    torch.testing.assert_close(output, expected.to(dtype), rtol=0.02, atol=0)
