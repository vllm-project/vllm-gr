# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Host contracts for folded HSTU attention and the caller-owned output buffer."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.fixture
def backend():
    pytest.importorskip("vllm")
    from vllm_gr.v1.attention.backends import hstu_attn

    return hstu_attn


def test_fold_and_publish(backend):
    state = backend.build_hstu_attention_metadata(
        [4, 2], [2, 1], context_len=1, device=torch.device("cpu")
    )
    assert state.query_start_loc.tolist() == [0, 6, 9]
    assert state.cu_seqlens_q.tolist() == [0, 5, 8]
    assert state.max_seq_len == 5
    assert state.scaling_seqlen == 5
    assert state.packed_tokens == 8
    assert state.num_targets.tolist() == [2, 1]
    assert state.max_num_targets == 2
    assert state.cu_seqlens_q.dtype == state.num_targets.dtype == torch.int32
    assert state.query_start_loc.dtype == torch.int32
    original = {"other": 1}
    obj = NS(additional_metadata=original)
    backend.attach_hstu_attention_metadata(obj, state)
    assert original == {"other": 1}
    assert obj.additional_metadata["other"] == 1
    assert obj.additional_metadata[backend.HSTU_ATTENTION_METADATA_KEY] is state
    assert backend.get_hstu_attention_metadata(obj) is state
    assert (
        backend.get_hstu_attention_metadata(
            NS(additional_metadata={backend.HSTU_ATTENTION_METADATA_KEY: 0})
        )
        is None
    )
    assert backend.find_hstu_attention_metadata({"skip": NS(), "layer": obj}) is state
    assert backend.find_hstu_attention_metadata(None) is None


def test_fold_separates_scaling_seqlen(backend):
    state = backend.build_hstu_attention_metadata(
        [9, 9], [1, 7], context_len=1, device=torch.device("cpu")
    )
    assert state.query_start_loc.tolist() == [0, 17, 28]
    assert state.cu_seqlens_q.tolist() == [0, 10, 20]
    assert state.max_seq_len == 10
    assert state.scaling_seqlen == 16
    assert state.packed_tokens == 20
    assert state.max_num_targets == 7


@pytest.mark.parametrize(
    ("lengths", "targets", "context_len"),
    [
        ([], [], 1),
        ([4], [2, 1], 1),
        ([2], [4], 1),
        ([-1], [1], 1),
        ([1], [-1], 1),
        ([4], [2], -1),
    ],
)
def test_bad_layout(backend, lengths, targets, context_len):
    with pytest.raises(ValueError):
        backend.build_hstu_attention_metadata(
            lengths, targets, context_len=context_len, device=torch.device("cpu")
        )


def _impl(backend, **overrides):
    args = {
        "num_heads": 4,
        "head_size": 128,
        "scale": 128**-0.5,
        "num_kv_heads": 4,
        "alibi_slopes": None,
        "sliding_window": None,
        "kv_cache_dtype": "auto",
    }
    return backend.HSTUAttentionImpl(**(args | overrides))


@pytest.mark.parametrize(
    "options",
    [
        {"attn_type": "encoder"},
        {"sliding_window": 1},
        {"alibi_slopes": [1.0]},
        {"sinks": torch.zeros(1)},
        {"logits_soft_cap": 1.0},
        {"kv_sharing_target_layer_name": "l"},
        {"kv_cache_dtype": "fp8"},
        {"num_kv_heads": 0},
        {"num_kv_heads": 3},
    ],
)
def test_invalid_attention_options(backend, options):
    error = ValueError if "num_kv_heads" in options else NotImplementedError
    with pytest.raises(error):
        _impl(backend, **options)


def test_output_buffer_and_metadata(backend):
    impl = _impl(backend)
    impl._forward_hstu_attention = Mock(return_value=torch.ones(8, 4, 128))
    q = torch.zeros(8, 4, 128)
    out = torch.full((9, 512), -1.0)
    cache = torch.ones(1)
    args = (None, q, q, q, cache)
    state = backend.build_hstu_attention_metadata(
        [4, 2], [2, 1], context_len=1, device=torch.device("cpu")
    )
    meta = NS()
    backend.attach_hstu_attention_metadata(meta, state)
    with pytest.raises(RuntimeError, match="requires attention metadata"):
        impl.forward(*args, None, out.fill_(-1))
    with pytest.raises(RuntimeError, match="metadata is missing"):
        impl.forward(*args, NS(), out.fill_(-1))
    with pytest.raises(ValueError, match="output buffer"):
        impl.forward(*args, meta, None)
    for key in ("output_scale", "output_block_scale"):
        with pytest.raises(NotImplementedError, match="quantization"):
            impl.forward(*args, meta, out.fill_(-1), **{key: cache})
    assert impl.forward(*args, meta, out.fill_(-1)) is out
    assert (out[:8] == 1).all() and (out[8] == -1).all() and cache.item() == 1
    impl._forward_hstu_attention.reset_mock()
    with pytest.raises(ValueError, match="packed_tokens 8"):
        impl.forward(None, q[:-1], q[:-1], q[:-1], cache, meta, out)
    impl._forward_hstu_attention.assert_not_called()
