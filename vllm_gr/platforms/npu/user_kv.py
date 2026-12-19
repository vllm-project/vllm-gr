# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""User KV admission from captures owned by the in-tree NPU backend."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.executor.abstract import Executor


@dataclass(frozen=True, slots=True)
class AscendUserKVGraphPolicy:
    prefill_bounds: Mapping[tuple[int, int], int]
    decode_shapes: frozenset[tuple[int, int]]

    def validate_deployment(self, width: int, batch_sizes: tuple[int, ...]) -> None:
        # The deployment also serves ordinary Beam. Only one supported User KV
        # shape needs to be usable here; admission checks each exact request.
        if not any((batch, width) in self.decode_shapes for batch in batch_sizes):
            raise ValueError(
                "gr.user_kv requires TND Prefill and xllm Beam FULL captures "
                f"at W={width} for a batch in gr.beam_batch_sizes={batch_sizes}"
            )

    def validate_decode_width(self, width: int, *, batch_size: int = 1) -> None:
        if (batch_size, width) not in self.decode_shapes:
            raise ValueError(
                "gr.user_kv requires TND Prefill and xllm Beam FULL captures "
                f"for B={batch_size}, W={width}"
            )

    def validate_prefill(self, query_tokens: int, kv_tokens: int, *, batch_size: int = 1) -> None:
        if self.prefill_bounds.get((query_tokens, batch_size), 0) < kv_tokens:
            raise ValueError(
                f"user_kv requires an exact TND Prefill capture for "
                f"Q={query_tokens}, B={batch_size}, KV={kv_tokens}"
            )


def validate_ascend_user_kv_startup(config: VllmConfig) -> None:
    if config.device_config.device_type != "npu":
        raise ValueError("gr.user_kv requires an Ascend NPU")
    if config.model_config.enforce_eager:
        raise ValueError("gr.user_kv requires graph mode")
    if config.parallel_config.world_size != 1:
        raise ValueError("gr.user_kv requires a single Ascend rank (world_size=1)")


def load_ascend_user_kv_graph_policy(executor: Executor) -> AscendUserKVGraphPolicy:
    reports = executor.collective_rpc("get_gr_beam_graph_runtime_stats")
    if not isinstance(reports, (list, tuple)) or len(reports) != 1:
        raise ValueError("gr.user_kv requires exactly one Ascend Worker graph report")
    stats = reports[0]
    invalid_report = "gr.user_kv received an invalid Ascend Worker graph report"
    if not isinstance(stats, Mapping):
        raise ValueError(invalid_report)
    kv_bounds = stats.get("gr_prefill_kv_bounds", {})
    if not isinstance(kv_bounds, Mapping):
        raise ValueError(invalid_report)
    try:
        bounds = {}
        for bucket, batch in stats.get("gr_prefill_captures", ()):
            if type(bucket) is not int or type(batch) is not int or min(bucket, batch) <= 0:
                raise ValueError(invalid_report)
            key = f"{bucket}:{batch}"
            if batch in (1, 2):
                bound = kv_bounds[key]
                if type(bound) is not int or not batch <= bucket <= batch * bound:
                    raise ValueError(invalid_report)
                bounds[bucket, batch] = bound
        batches = {b for _, b in bounds}
        shapes = set()
        for batch, width in stats.get("decode_shapes", ()):
            if type(batch) is not int or type(width) is not int or min(batch, width) <= 0:
                raise ValueError(invalid_report)
            if batch in batches:
                shapes.add((batch, width))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(invalid_report) from error
    if not shapes:
        raise ValueError("gr.user_kv requires TND Prefill and xllm Beam FULL captures")
    return AscendUserKVGraphPolicy(bounds, frozenset(shapes))
