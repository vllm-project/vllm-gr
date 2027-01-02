# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Host contracts for folded HSTU attention and the caller-owned output buffer."""

from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from tests.helpers.hstu_attention import make_hstu_impl

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.fixture  # type: ignore[misc]
def backend() -> Any:
    pytest.importorskip("vllm")
    from vllm_gr.v1.attention.backends import hstu_attn

    return hstu_attn


def test_fold_and_publish(backend: Any) -> None:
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


@pytest.mark.parametrize(  # type: ignore[misc]
    ("context_len", "expected_cu_seqlens_q", "expected_max_seq_len", "expected_packed_tokens"),
    [
        (0, [0, 4, 6], 4, 6),
        (2, [0, 6, 10], 6, 10),
    ],
)
def test_fold_honors_non_default_context_len(
    backend: Any,
    context_len: int,
    expected_cu_seqlens_q: list[int],
    expected_max_seq_len: int,
    expected_packed_tokens: int,
) -> None:
    state = backend.build_hstu_attention_metadata(
        [4, 2], [2, 1], context_len=context_len, device=torch.device("cpu")
    )
    assert state.query_start_loc.tolist() == [0, 6, 9]
    assert state.cu_seqlens_q.tolist() == expected_cu_seqlens_q
    assert state.max_seq_len == expected_max_seq_len
    assert state.scaling_seqlen == expected_max_seq_len
    assert state.packed_tokens == expected_packed_tokens
    assert state.max_num_targets == 2


@pytest.mark.parametrize(  # type: ignore[misc]
    ("target_counts", "expected_query_start_loc"),
    [([1, 7], [0, 17, 28]), ([7, 1], [0, 11, 28])],
)
def test_fold_separates_scaling_seqlen(
    backend: Any, target_counts: list[int], expected_query_start_loc: list[int]
) -> None:
    state = backend.build_hstu_attention_metadata(
        [9, 9], target_counts, context_len=1, device=torch.device("cpu")
    )
    assert state.query_start_loc.tolist() == expected_query_start_loc
    assert state.cu_seqlens_q.tolist() == [0, 10, 20]
    assert state.max_seq_len == 10
    assert state.scaling_seqlen == 16
    assert state.packed_tokens == 20
    assert state.max_num_targets == 7


def test_fold_uses_longest_folded_length_when_longest_is_second(backend: Any) -> None:
    state = backend.build_hstu_attention_metadata(
        [4, 6], [1, 5], context_len=1, device=torch.device("cpu")
    )
    assert state.query_start_loc.tolist() == [0, 7, 14]
    assert state.cu_seqlens_q.tolist() == [0, 5, 12]
    assert state.max_seq_len == 7
    assert state.scaling_seqlen == 9
    assert state.packed_tokens == 12
    assert state.max_num_targets == 5


@pytest.mark.parametrize(  # type: ignore[misc]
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
def test_bad_layout(backend: Any, lengths: list[int], targets: list[int], context_len: int) -> None:
    with pytest.raises(ValueError):
        backend.build_hstu_attention_metadata(
            lengths, targets, context_len=context_len, device=torch.device("cpu")
        )


def test_attach_fanout_and_query_start_loc(backend: Any) -> None:
    state = backend.build_hstu_attention_metadata(
        [4, 2], [2, 1], context_len=1, device=torch.device("cpu")
    )
    first = NS()
    second = NS(additional_metadata={"keep": 1})
    backend.attach_hstu_attention_metadata([first, {"layer": second}], state)
    assert backend.get_hstu_attention_metadata(first) is state
    assert backend.get_hstu_attention_metadata(second) is state
    assert second.additional_metadata["keep"] == 1
    short = NS(query_start_loc=(0, 2))
    exact = NS(query_start_loc=(0, 2, 3))
    assert backend.get_query_start_loc([short, {"layer": exact}], 2).tolist() == [0, 2, 3]
    with pytest.raises(RuntimeError, match="query_start_loc"):
        backend.get_query_start_loc([NS()], 1)


def _impl(backend: Any, **overrides: Any) -> Any:
    return make_hstu_impl(backend.HSTUAttentionImpl, **overrides)


@pytest.mark.parametrize(  # type: ignore[misc]
    ("options", "error"),
    [
        ({"attn_type": "encoder"}, NotImplementedError),
        ({"sliding_window": 1}, NotImplementedError),
        ({"alibi_slopes": [1.0]}, NotImplementedError),
        ({"sinks": torch.zeros(1)}, NotImplementedError),
        ({"logits_soft_cap": 1.0}, NotImplementedError),
        ({"kv_sharing_target_layer_name": "l"}, NotImplementedError),
        ({"kv_cache_dtype": "fp8"}, NotImplementedError),
        ({"num_kv_heads": 0}, ValueError),
        ({"num_kv_heads": 3}, ValueError),
    ],
)
def test_invalid_attention_options(
    backend: Any, options: dict[str, Any], error: type[Exception]
) -> None:
    with pytest.raises(error):
        _impl(backend, **options)


def test_output_buffer_and_metadata(backend: Any) -> None:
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
    assert impl.forward(*args, None, out.fill_(-1)) is out
    assert not out.any()
    impl._forward_hstu_attention.assert_not_called()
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
