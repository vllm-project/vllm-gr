# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""CUDA HSTU backend contract without running the FBGEMM kernel.

The wrapper is exercised with a spy and a mocked supported CUDA capability,
so these cases only need the vLLM CUDA backend import and never touch a device.
"""

from unittest.mock import Mock

import pytest
import torch

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def _module():
    return pytest.importorskip("vllm_gr.v1.attention.backends.cuda.hstu_attn")


@pytest.fixture
def supported_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda *args, **kwargs: (9, 0),
    )


def _impl(module):
    return module.CudaHSTUAttentionImpl(
        num_heads=4,
        head_size=128,
        scale=128**-0.5,
        num_kv_heads=4,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
    )


def test_cuda_varlen_arguments(monkeypatch, supported_cuda):
    """GPU-02: the folded batch and both offsets reach the kernel once."""
    module = _module()
    hstu_attn = pytest.importorskip("vllm_gr.v1.attention.backends.hstu_attn")
    spy = Mock(return_value=torch.zeros(8, 4, 128))
    monkeypatch.setattr(module, "_get_hstu_attn", lambda: spy)

    query, key, value = (torch.zeros(8, 4, 128) for _ in range(3))
    state = hstu_attn.build_hstu_attention_metadata(
        [4, 2], [2, 1], context_len=1, device=torch.device("cpu")
    )
    impl = _impl(module)
    out = impl._forward_hstu_attention(query, key, value, state)

    spy.assert_called_once()
    kwargs = spy.call_args.kwargs
    assert kwargs["q"] is query and kwargs["k"] is key and kwargs["v"] is value
    # One folded layout: query and key share the offsets and the maximum length.
    assert kwargs["cu_seqlens_q"] is state.cu_seqlens_q
    assert kwargs["cu_seqlens_k"] is state.cu_seqlens_q
    assert kwargs["max_seqlen_q"] == kwargs["max_seqlen_k"] == 5
    assert kwargs["scaling_seqlen"] == 5
    assert kwargs["alpha"] == pytest.approx(128**-0.5)
    assert kwargs["num_targets"] is state.num_targets
    assert kwargs["num_contexts"] is None
    assert kwargs["target_group_size"] == 1
    assert kwargs["window_size"] == (-1, 0)
    assert kwargs["rab"] is None and kwargs["has_drab"] is False
    assert kwargs["seqused_q"] is None and kwargs["seqused_k"] is None
    assert out.shape == (8, 4, 128)


def test_cuda_backend_contract():
    """GPU-04: name, classes, block sizes and shared contract boundaries."""
    module = _module()
    from vllm.v1.attention.backend import AttentionCGSupport, AttentionType

    backend = module.CudaHSTUAttentionBackend
    assert backend.get_name() == "CUSTOM"
    assert backend.get_impl_cls() is module.CudaHSTUAttentionImpl
    assert backend.get_builder_cls() is module.CudaHSTUAttentionMetadataBuilder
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
