# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Packed ranking requests with shared history and one token per candidate."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend_native.ops import segment_aware_ragged_attention as segmented

_SCALE = 128**-0.5
_HISTORY = 128
_REQUESTS = ((3, 4), (2, 3))
_Request = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@pytest.fixture
def requests() -> list[_Request]:
    rng = torch.Generator().manual_seed(7)
    return [
        (
            torch.randn(_HISTORY + interaction + candidates, 8, 128, generator=rng).bfloat16(),
            torch.randn(_HISTORY + interaction + candidates, 2, 128, generator=rng).bfloat16(),
            torch.rand(_HISTORY + interaction + candidates, 2, 128, generator=rng)
            .mul(2)
            .sub(1)
            .bfloat16(),
        )
        for interaction, candidates in _REQUESTS
    ]


def _reference(request: _Request, interaction: int, cached: bool) -> torch.Tensor:
    query, key, value = (tensor.double() for tensor in request)
    history_and_interaction = _HISTORY + interaction
    q_index = torch.arange(_HISTORY if cached else 0, len(query))[:, None]
    kv_index = torch.arange(len(query))[None, :]
    # History is causal. Interaction tokens share history and see each other.
    # Candidates may only see history, the interaction, and their own token.
    mask = torch.where(
        q_index < _HISTORY,
        kv_index <= q_index,
        (kv_index < history_and_interaction) | (kv_index == q_index),
    )
    query = query[_HISTORY if cached else 0 :]
    key, value = (tensor.repeat_interleave(4, dim=1) for tensor in (key, value))
    logits = torch.einsum("qhd,khd->hqk", query, key) * _SCALE
    weights = logits.masked_fill(~mask, -torch.inf).softmax(dim=-1)
    return torch.einsum("hqk,khd->qhd", weights, value)


def _pack(
    requests: list[_Request], cached: bool
) -> tuple[
    _Request,
    segmented.SegmentPrefillMetadata,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    start = _HISTORY if cached else 0
    q1, q2 = (len(request[0]) - start for request in requests)
    offsets = tuple(
        (0, _HISTORY, _HISTORY + interaction, _HISTORY + interaction + candidates)
        for interaction, candidates in _REQUESTS
    )
    metadata = segmented.SegmentPrefillMetadata(
        (0, q1, q1 + q2), offsets, (0, 1, 2), ((2,), (0,)) if cached else ()
    )
    first, second = requests
    inputs = tuple(torch.cat((a[start:], b[start:])) for a, b in zip(first, second, strict=True))
    caches = tuple(
        torch.stack((b[:_HISTORY], torch.zeros_like(a[:_HISTORY]), a[:_HISTORY]))
        if cached
        else None
        for a, b in zip(first[1:], second[1:], strict=True)
    )
    return (inputs[0], inputs[1], inputs[2]), metadata, caches[0], caches[1]


@pytest.mark.l2
@pytest.mark.cpu_test
@pytest.mark.parametrize("cached", [False, True], ids=["cold", "paged"])
def test_prefill_packs_acl_arguments(
    requests: list[_Request], cached: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs, metadata, kc, vc = _pack(requests, cached)
    output = torch.empty_like(inputs[0])
    mock = Mock(return_value=output)
    monkeypatch.setattr(segmented, "_require_ascend950", Mock())
    op_api = "/test/vllm_gr_segment_attention/op_api/lib/libcust_opapi.so"
    monkeypatch.setattr(segmented, "_load_segment_attention", lambda: (mock, op_api))

    assert (
        segmented.segment_aware_ragged_prefill(
            *inputs, metadata, scale=_SCALE, key_cache=kc, value_cache=vc
        )
        is output
    )
    args = mock.call_args.args
    for actual, expected in zip(args[:3], inputs, strict=True):
        assert actual is expected
    for actual, expected in (
        (args[3], (0, 7, 12) if cached else (0, 135, 268)),
        (args[4], ((0, 128, 131, 135), (0, 128, 130, 133))),
        (args[5], (0, 1, 2)),
        (args[6], (128, 128) if cached else (0, 0)),
        (args[9], ((2,), (0,)) if cached else ((-1,), (-1,))),
    ):
        torch.testing.assert_close(actual, torch.tensor(expected, dtype=torch.int32))
    if cached:
        assert args[7] is kc and args[8] is vc
    else:
        assert args[7].shape == args[8].shape == (1, 128, 2, 128)
    torch.testing.assert_close(args[10], torch.tensor(_SCALE, dtype=torch.float32))
    assert args[11] == op_api


@pytest.mark.l1
@pytest.mark.cpu_test
def test_prefill_rejects_invalid_segments_and_cache_pages(requests: list[_Request]) -> None:
    inputs, metadata, kc, vc = _pack(requests, cached=True)
    for invalid, message in (
        (replace(metadata, segment_rules=(0, 1, 3)), "Segment rules"),
        (replace(metadata, segment_rules=(1, 0, 2)), "Segment rule 1"),
        (replace(metadata, segment_rules=(0, 1, 1)), "Segment rule 1"),
        (
            replace(metadata, segment_offsets=((0, 128, 131, 136), metadata.segment_offsets[1])),
            "Invalid logical segment offsets",
        ),
        (replace(metadata, prefix_pages=((3,), (0,))), "Invalid prefix cache page"),
    ):
        with pytest.raises(ValueError, match=message):
            segmented.segment_aware_ragged_prefill(
                *inputs, invalid, scale=_SCALE, key_cache=kc, value_cache=vc
            )


@pytest.mark.l1
@pytest.mark.cpu_test
def test_metadata_accepts_1024_candidate_segments() -> None:
    rules = (0, 1, *((2,) * 1025))
    metadata = segmented.SegmentPrefillMetadata(
        (0, len(rules)), (tuple(range(len(rules) + 1)),), rules
    )
    assert metadata._validate(len(rules), cache_pages=0) == (0,)


@pytest.mark.l1
@pytest.mark.cpu_test
def test_prefill_reports_missing_installed_operator(
    requests: list[_Request], monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs, metadata, _, _ = _pack(requests, cached=False)
    monkeypatch.setattr(segmented, "_require_ascend950", Mock())
    monkeypatch.delenv(segmented._BINDING_ENV, raising=False)
    with pytest.raises(RuntimeError, match=segmented._BINDING_ENV):
        segmented.segment_aware_ragged_prefill(*inputs, metadata, scale=_SCALE)


@pytest.mark.l1
@pytest.mark.cpu_test
def test_loader_selects_own_opp_vendor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    binding = tmp_path / "_vllm_gr_segment_attention.so"
    binding.touch()
    other = tmp_path / "other_vendor"
    vendor = tmp_path / segmented._OPP_VENDOR
    relative_library = Path("op_api/lib/libcust_opapi.so")
    for directory in (other, vendor):
        library = directory / relative_library
        library.parent.mkdir(parents=True)
        library.touch()
    monkeypatch.setenv(segmented._BINDING_ENV, str(binding))
    monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", str(other))
    load = Mock()
    op = Mock()
    monkeypatch.setattr(torch.ops, "load_library", load)
    monkeypatch.setattr(torch.ops.vllm_gr, "segment_aware_ragged_attention", op, raising=False)

    segmented._load_segment_attention.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="OPP package"):
            segmented._load_segment_attention()
        load.assert_not_called()
        monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", os.pathsep.join(map(str, (other, vendor))))
        assert segmented._load_segment_attention() == (op, str(vendor / relative_library))
        load.assert_called_once_with(str(binding))
    finally:
        segmented._load_segment_attention.cache_clear()


def _require_ascend950_operator() -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or torch.npu.get_soc_version() != segmented.ASCEND_950_SOC:
        pytest.skip("Requires Ascend 950")
    if segmented._BINDING_ENV not in os.environ:
        pytest.skip("Requires the built vLLM-GR segment attention binding")


@pytest.mark.l2
@pytest.mark.npu_test
@pytest.mark.parametrize("cached", [False, True], ids=["cold", "paged"])
def test_prefill_matches_dense_scoring_reference(requests: list[_Request], cached: bool) -> None:
    _require_ascend950_operator()
    inputs, metadata, kc, vc = _pack(requests, cached)
    reference = torch.cat(
        [
            _reference(request, interaction, cached)
            for request, (interaction, _) in zip(requests, _REQUESTS, strict=True)
        ]
    )
    query, key, value = (tensor.npu() for tensor in inputs)
    device_kc = kc.npu() if kc is not None else None
    device_vc = vc.npu() if vc is not None else None

    def run(values: torch.Tensor) -> torch.Tensor:
        return segmented.segment_aware_ragged_prefill(
            query, key, values, metadata, scale=_SCALE, key_cache=device_kc, value_cache=device_vc
        ).cpu()

    actual = run(value)
    assert actual.dtype == torch.bfloat16
    errors = (actual.double() - reference).abs()
    candidate_errors = torch.cat(
        [
            errors[end - candidates : end]
            for end, (_, candidates) in zip(metadata.query_start_loc[1:], _REQUESTS, strict=True)
        ]
    )
    error = errors.max().item()
    candidate_error = candidate_errors.max().item()
    print(f"Max absolute error: {error:.8f}; candidate error: {candidate_error:.8f}")
    assert error < 0.01
    assert candidate_error < 0.005
    # A candidate can observe its own V, but the other rows cannot see it.
    candidate = metadata.query_start_loc[1] - _REQUESTS[0][1]
    modified_value = inputs[2].clone()
    modified_value[candidate].fill_(2)
    modified = run(modified_value.npu())
    assert (actual[candidate] != modified[candidate]).any()
    unchanged = torch.arange(len(actual)) != candidate
    torch.testing.assert_close(actual[unchanged], modified[unchanged], rtol=0, atol=0)

    if kc is not None and vc is not None and device_kc is not None and device_vc is not None:
        torch.testing.assert_close(device_kc.cpu(), kc, rtol=0, atol=0)
        torch.testing.assert_close(device_vc.cpu(), vc, rtol=0, atol=0)


@pytest.mark.l2
@pytest.mark.npu_test
@pytest.mark.parametrize("batch_size", [1, 2], ids=["single", "paired"])
@pytest.mark.parametrize("final_rule", [0, 2], ids=["causal", "private"])
def test_final_segment_visibility_across_tiles(batch_size: int, final_rule: int) -> None:
    _require_ascend950_operator()
    length = 512
    metadata = segmented.SegmentPrefillMetadata(
        tuple(i * length for i in range(batch_size + 1)),
        ((0, 128, 256, length),) * batch_size,
        (0, 1, final_rule),
    )
    query = torch.zeros(batch_size * length, 8, 64, dtype=torch.bfloat16)
    key = torch.zeros(batch_size * length, 2, 64, dtype=torch.bfloat16)
    value = torch.zeros_like(key)
    value.view(batch_size, length, 2, 64)[:, 256:384].fill_(1)

    actual = segmented.segment_aware_ragged_prefill(
        query.npu(), key.npu(), value.npu(), metadata, scale=0.125
    ).cpu()
    # With zero logits, each row averages its visible V. The causal row at
    # position 384 sees 128 ones among 385 keys. A rule-2 row sees none of them.
    last_tile = actual.view(batch_size, length, 8, 64)[:, 384:].float()
    if final_rule == 0:
        visible = torch.arange(385, length + 1, dtype=torch.float32)
        expected = (128 / visible).view(1, -1, 1, 1).expand_as(last_tile)
        torch.testing.assert_close(last_tile, expected, rtol=0, atol=0.002)
    else:
        torch.testing.assert_close(last_tile, torch.zeros_like(last_tile), rtol=0, atol=0)
