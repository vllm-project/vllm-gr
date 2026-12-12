# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Native User KV admission is derived from actual captured graph shapes."""

from types import SimpleNamespace

import pytest

from vllm_gr.platforms.npu.user_kv import load_ascend_user_kv_graph_policy

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def test_native_policy_admits_only_exact_tnd_and_single_batch_decode() -> None:
    def collective_rpc(name: str) -> list[dict[str, object]]:
        assert name == "get_gr_beam_graph_runtime_stats"
        return [
            {
                "max_kvlen": 512,
                "prefill_shapes": [("TND", 8, 0), ("BSND", 16, 1)],
                "decode_shapes": [(1, 4), (2, 8)],
            }
        ]

    policy = load_ascend_user_kv_graph_policy(SimpleNamespace(collective_rpc=collective_rpc))
    policy.validate_prefill(8, 136)
    policy.validate_decode_width(4)
    for query, kv in ((16, 16), (7, 136), (8, 513)):
        with pytest.raises(ValueError, match="exact TND"):
            policy.validate_prefill(query, kv)
    with pytest.raises(ValueError, match="captured xllm"):
        policy.validate_decode_width(8)


def test_native_policy_fails_without_required_captures() -> None:
    executor = SimpleNamespace(
        collective_rpc=lambda _: [
            {
                "max_kvlen": 512,
                "prefill_shapes": [("BSND", 8, 1)],
                "decode_shapes": [(1, 4)],
            }
        ]
    )
    with pytest.raises(ValueError, match="requires B=1 TND"):
        load_ascend_user_kv_graph_policy(executor)
