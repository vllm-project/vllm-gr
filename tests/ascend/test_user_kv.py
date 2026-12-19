# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Native User KV admission is derived from actual captured graph shapes."""

from types import SimpleNamespace

import pytest

from vllm_gr.platforms.npu.user_kv import load_ascend_user_kv_graph_policy

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def test_native_policy_admits_only_exact_tnd_and_matching_full_decode() -> None:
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
    policy.validate_prefill(8, 136)
    policy.validate_decode_width(4)
    policy.validate_prefill(1024, 512, batch_size=2)
    policy.validate_decode_width(8, batch_size=2)
    for query, kv in ((16, 16), (7, 136), (8, 513)):
        with pytest.raises(ValueError, match="exact TND"):
            policy.validate_prefill(query, kv)
    with pytest.raises(ValueError, match="xllm Beam FULL"):
        policy.validate_decode_width(8)


@pytest.mark.parametrize(  # type: ignore[misc]
    "batch,bounds,message",
    [(2, {"1024:2": 512}, "requires TND"), (1, {}, "invalid"), (1, {"1024:1": 512}, "invalid")],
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
