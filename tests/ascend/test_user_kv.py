# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Native User KV admission is derived from actual captured graph shapes."""

from types import SimpleNamespace

import pytest

from vllm_gr.platforms.npu.gr.user_kv import (
    AscendUserKVGraphPolicy,
    load_ascend_user_kv_graph_policy,
)

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def test_native_policy_admits_only_exact_tnd_and_single_batch_decode() -> None:
    def collective_rpc(name: str) -> list[dict[str, object]]:
        assert name == "get_gr_beam_graph_runtime_stats"
        return [
            {
                "gr_prefill_captures": [(8, 1), (1024, 2)],
                "gr_prefill_kv_bounds": {"8:1": 512, "1024:2": 512},
                "decode_shapes": [(1, 4), (2, 8)],
            }
        ]

    policy = load_ascend_user_kv_graph_policy(SimpleNamespace(collective_rpc=collective_rpc))
    assert not policy.supports_repeat_prefill(136, 8, 136)
    policy.validate_prefill(8, 136)
    policy.validate_decode_width(4)
    for query, kv in ((16, 16), (7, 136), (8, 513)):
        with pytest.raises(ValueError, match="exact TND"):
            policy.validate_prefill(query, kv)
    with pytest.raises(ValueError, match="captured xllm"):
        policy.validate_decode_width(8)


def test_repeat_write_requires_worker_qualification_and_cold_and_suffix_graphs() -> None:
    stats: dict[str, object] = {
        "gr_prefill_captures": [(128, 1), (1152, 1)],
        "gr_prefill_kv_bounds": {"128:1": 2048, "1152:1": 2048},
        "decode_shapes": [(1, 128)],
        "user_kv_repeat_shapes": [(1152, 128)],
    }
    executor = SimpleNamespace(collective_rpc=lambda _: [stats])
    policy = load_ascend_user_kv_graph_policy(executor)
    assert policy.supports_repeat_prefill(1152, 128, 1152)
    assert not policy.supports_repeat_prefill(1152, 128, 1088)
    assert not policy.supports_repeat_prefill(1152, 64, 1152)
    assert not policy.supports_repeat_prefill(1024, 128, 1024)
    for invalid in ([(1152, 64)], [(2048, 128)], [(1152, 1152)], [("1152", 128)], [128]):
        stats["user_kv_repeat_shapes"] = invalid
        with pytest.raises(ValueError, match="invalid Ascend Worker graph report"):
            load_ascend_user_kv_graph_policy(executor)


def test_repeat_groups_require_matching_prefix_and_consistent_capture_report() -> None:
    lengths = [64, 96, 128, 192, 1088, 1120, 1152]
    groups = [(1088, 64, 1088), (1120, 96, 1120), (1152, 128, 1088)]
    stats: dict[str, object] = {
        "gr_prefill_captures": [(n, 1) for n in lengths],
        "gr_prefill_kv_bounds": {f"{n}:1": 2048 for n in lengths},
        "decode_shapes": [(1, 128)],
        "user_kv_repeat_shapes": [(n, q) for n, q, _ in groups] + [(1088, 192)],
        "user_kv_repeat_groups": groups,
    }
    executor = SimpleNamespace(collective_rpc=lambda _: [stats])
    policy = load_ascend_user_kv_graph_policy(executor)
    assert policy.supports_repeat_prefill(1152, 128, 1088)
    assert policy.supports_repeat_prefill(1088, 64, 1152)
    assert not policy.supports_repeat_prefill(1120, 96, 1088)
    assert not policy.supports_repeat_prefill(1088, 192, 1152)
    assert not policy.supports_repeat_prefill(1088, 64, 1024)
    for invalid in (
        [(1152, 128, 1088)],  # absent representative
        [*groups, (1088, 64, 1152)],  # duplicate
        [*groups, (1152, 192, 1088)],  # unverified graph
        [(1088, 64, "1088")],
    ):
        stats["user_kv_repeat_groups"] = invalid
        with pytest.raises(ValueError, match="invalid Ascend Worker graph report"):
            load_ascend_user_kv_graph_policy(executor)


@pytest.mark.parametrize(  # type: ignore[misc]
    "batch,bounds,message",
    [(2, {"1024:2": 512}, "requires B=1 TND"), (1, {}, "invalid"), (1, {"1024:1": 512}, "invalid")],
)
def test_native_policy_fails_without_required_captures(
    batch: int, bounds: dict[str, int], message: str
) -> None:
    executor = SimpleNamespace(
        collective_rpc=lambda _: [
            {
                "gr_prefill_captures": [(1024, batch)],
                "gr_prefill_kv_bounds": bounds,
                "decode_shapes": [(1, 4)],
            }
        ]
    )
    with pytest.raises(ValueError, match=message):
        load_ascend_user_kv_graph_policy(executor)


@pytest.mark.parametrize(  # type: ignore[misc]
    "bounds",
    (
        {1: 512, 16: 512, 384: 512},
        {1: 8, 3: 384},
        {16: 128, 384: 512},
        {384: 1024},
    ),
)
@pytest.mark.parametrize("max_model_len", [None, 257, 512, 1025])  # type: ignore[misc]
@pytest.mark.parametrize("history_length", [4, 128, 256, 320, 384, 512])  # type: ignore[misc]
def test_native_policy_supports_only_captured_reuse_suffixes(
    bounds: dict[int, int], max_model_len: int | None, history_length: int
) -> None:
    policy = AscendUserKVGraphPolicy(bounds, frozenset({128}))
    limit = max(bounds.values(), default=0)
    if max_model_len is not None:
        limit = min(limit, max_model_len - 1)
    expected = False
    for prompt_length in range(history_length, limit + 1):
        pages = min(history_length // 128, (prompt_length - 1) // 128)
        if pages <= 0:
            continue
        query = prompt_length - pages * 128
        try:
            policy.validate_prefill(query, prompt_length)
        except ValueError:
            continue
        expected = True
        break
    assert policy.supports_reuse(history_length, 128, max_model_len) is expected


def test_native_policy_rejects_unusable_auto_retain_history() -> None:
    policy = AscendUserKVGraphPolicy({1: 512, 16: 512, 384: 512}, frozenset({128}))
    assert policy.supports_reuse(128, 128, 512)
    assert not policy.supports_reuse(320, 128, 512)


def test_native_policy_keeps_one_decode_token_before_model_limit() -> None:
    policy = AscendUserKVGraphPolicy({384: 512}, frozenset({128}))
    assert not policy.supports_reuse(128, 128, 512)
    assert policy.supports_reuse(128, 128, 513)


def test_native_policy_supports_shorter_reuse_within_model_limit() -> None:
    policy = AscendUserKVGraphPolicy({128: 256}, frozenset({128}))
    assert policy.supports_reuse(256, 128, None)
    assert policy.supports_reuse(256, 128, 257)
    assert not policy.supports_reuse(256, 128, 256)


def test_native_policy_reserves_table_generation_budget() -> None:
    policy = AscendUserKVGraphPolicy({16: 512, 382: 512}, frozenset({128}), generation_budget=3)
    assert policy.supports_reuse(128, 128, 512)
    assert not policy.supports_reuse(255, 128, 512)

    unconstrained = AscendUserKVGraphPolicy({16: 512, 382: 512}, frozenset({128}))
    assert unconstrained.supports_reuse(255, 128, 512)
