# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""User KV admission from captures owned by the in-tree NPU backend."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from vllm_ascend_native.graph.user_kv import supports_repeat_source
from vllm_gr.v1.core.user_kv_cache import UserKVPrefillUnavailable

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.executor.abstract import Executor


@dataclass(frozen=True, slots=True)
class AscendUserKVGraphPolicy:
    prefill_bounds: Mapping[tuple[int, int], int]
    decode_shapes: frozenset[tuple[int, int]]
    repeat_shapes: frozenset[tuple[int, int]] = frozenset()

    # (full, query) -> representative full length for this exact cached prefix.
    repeat_groups: Mapping[tuple[int, int], int] = field(default_factory=dict)

    def supports_repeat_prefill(self, prompt_length: int, query: int, source_length: int) -> bool:
        target = (prompt_length, query)
        if (
            target not in self.repeat_shapes
            or self.prefill_bounds.get((query, 1), 0) < prompt_length
        ):
            return False
        return supports_repeat_source(self.repeat_groups, prompt_length, query, source_length)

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
            raise UserKVPrefillUnavailable(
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
        repeat_shapes = frozenset((p, q) for p, q in stats.get("user_kv_repeat_shapes", ()))
        groups = {}
        for p, q, anchor in stats.get("user_kv_repeat_groups", ()):
            if (p, q) in groups or any(type(x) is not int for x in (p, q, anchor)):
                raise ValueError(invalid_report)
            groups[p, q] = anchor
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(invalid_report) from error
    if not shapes:
        raise ValueError("gr.user_kv requires TND Prefill and xllm Beam FULL captures")
    if any(
        type(p) is not int
        or type(q) is not int
        or not 0 < q < p
        or (p, 1) not in bounds
        or bounds.get((q, 1), 0) < p
        for p, q in repeat_shapes
    ):
        raise ValueError(invalid_report)
    if any(
        (p, q) not in repeat_shapes or groups.get((anchor, anchor - (p - q))) != anchor
        for (p, q), anchor in groups.items()
    ):
        raise ValueError(invalid_report)
    return AscendUserKVGraphPolicy(bounds, frozenset(shapes), repeat_shapes, groups)
