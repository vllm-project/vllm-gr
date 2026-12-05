# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""Test-only forward metadata/replay counters; no model-operator instrumentation."""

from __future__ import annotations

import math
from collections.abc import Callable
from enum import Enum
from inspect import signature
from numbers import Integral
from typing import Any

import torch


def _plain(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return _plain(value.detach().cpu().tolist())
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _snapshot(value: Any) -> Any:
    """Copy small metadata without synchronizing device tensors to the host."""
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, Enum):
        return value.name
    if isinstance(value, Integral) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (list, tuple)):
        return [_snapshot(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return f"unavailable:{type(value).__name__}"


class NPUForwardTrace:
    """Observe the runner boundary outside compiled/captured model code."""

    def __init__(self, runner: Any, get_context: Callable[[], Any]) -> None:
        self.runner = runner
        self.events: list[dict[str, Any]] = []
        original = runner._model_forward
        call_signature = signature(original)
        self.had_override = "_model_forward" in vars(runner)
        self.original_override = vars(runner).get("_model_forward")
        self.closed = False

        def prefill_replays() -> dict[Any, int]:
            prefill = getattr(runner, "_prefill_graph_runner", None)
            return dict(getattr(prefill, "_replays_by_bucket", {}))

        @torch.inference_mode()
        def forward(*args: Any, **kwargs: Any) -> Any:
            plan = getattr(runner, "_gr_npu_stage_plan", None)
            if plan is None:
                return original(*args, **kwargs)
            execution = plan.execution
            bound = call_signature.bind(*args, **kwargs).arguments
            context = get_context()
            compilation = runner.vllm_config.compilation_config
            descriptor = getattr(context, "batch_descriptor", None)
            padded = bound["num_tokens_padded"]
            if execution.batch_size != 2 or not 0 < padded <= 512:
                raise RuntimeError("forward tracing only supports the bounded B=2 test")
            event = dict(
                stage=execution.stage_index,
                kind=execution.kind,
                compilation_mode=_snapshot(compilation.mode),
                configured_graph_mode=_snapshot(compilation.cudagraph_mode),
                capture_sizes=list(compilation.cudagraph_capture_sizes or []),
                enforce_eager=runner.model_config.enforce_eager,
                runtime_mode=_snapshot(context.cudagraph_runtime_mode),
                skip_compiled=context.skip_compiled,
                batch_descriptor={
                    key: _snapshot(getattr(descriptor, key, None))
                    for key in ("num_tokens", "num_reqs", "uniform", "has_lora")
                },
                actual_tokens=plan.model_token_count,
                padded_tokens=int(padded),
                model_wrapper=type(runner.model).__name__,
            )
            if execution.kind == "prefill":
                # Values are the real arguments, not reconstructed prompt IDs.
                for field in ("input_ids", "positions"):
                    tensor = bound.get(field)
                    event[field] = _snapshot(tensor)
                    event[f"{field}_shape"] = list(tensor.shape) if tensor is not None else None
                event["runner_logits_indices"] = _snapshot(getattr(runner, "logits_indices", None))
                event["input_request_ids"] = list(runner.input_batch.req_ids)
                metadata = context.attn_metadata
                # This TP=1, non-ubatched test observes the first attention layer.
                first = next(iter(metadata.values()), None) if isinstance(metadata, dict) else None
                event["attention_metadata_type"] = type(first).__name__
                event["attention"] = {
                    field: _snapshot(getattr(first, field, None))
                    for field in (
                        "attn_state",
                        "num_actual_tokens",
                        "num_prefills",
                        "num_decodes",
                        "query_start_loc",
                        "seq_lens",
                        "seq_lens_cpu",
                        "seq_lens_list",
                        "actual_seq_lengths_q",
                        "slot_mapping",
                    )
                }
            self.events.append(event)
            before = prefill_replays()
            try:
                return original(*args, **kwargs)
            finally:
                after = prefill_replays()
                # A separate GR Prefill graph can intercept _model_forward;
                # report this explicitly, not as native runtime-mode evidence.
                event["gr_prefill_replay_delta"] = {
                    str(bucket): count - before.get(bucket, 0)
                    for bucket, count in after.items()
                    if count != before.get(bucket, 0)
                }

        runner._model_forward = forward

    def finish(self) -> list[dict[str, Any]]:
        if not self.closed:
            if self.had_override:
                self.runner._model_forward = self.original_override
            else:
                del self.runner._model_forward
            self.closed = True
        events = _plain(self.events)
        self.events.clear()
        return events  # type: ignore[no-any-return]


class NPUV2BeamTrace:
    """Observe the real GR frame, eager input metadata and graph replay counters."""

    def __init__(self, runner: Any, *, capture_prefill_inputs: bool = False) -> None:
        from vllm_gr.v1.beam.dispatch import GR_STAGE_OUTPUT_ATTR
        from vllm_gr.v1.beam.execution_batch import BeamBatchExecutionView

        self.runtime = runner._gr_ascend_beam
        self.execution = self.runtime.beam_execution
        self.events: list[dict[str, Any]] = []
        execute = self.execution.execute
        forward = self.runtime._forward
        prepare = self.runtime.prepare_inputs
        self._originals = (
            (self.execution, "execute", vars(self.execution).get("execute")),
            (self.runtime, "_forward", vars(self.runtime).get("_forward")),
            (self.runtime, "prepare_inputs", vars(self.runtime).get("prepare_inputs")),
        )
        event: dict[str, Any] | None = None

        def observe_execute(frame: Any) -> Any:
            nonlocal event
            (metadata,) = getattr(frame, GR_STAGE_OUTPUT_ATTR).values()
            view = BeamBatchExecutionView.from_stage_metadata(metadata)
            params = metadata.beam_params
            event = dict(
                stage=view.stage_index,
                session_id=metadata.session_id,
                owner_generation=metadata.owner_generation,
                request_ids=view.request_ids,
                kind=view.kind,
                input_width=view.input_width,
                output_width=view.output_width,
                candidate_top_k=view.candidate_top_k,
                dynamic_state=(
                    metadata.output_options.num_return_sequences < params.beam_width
                    or any(
                        width != params.beam_width for width in (params.dynamic_beam_widths or ())
                    )
                ),
                enforce_eager=runner.model_config.enforce_eager,
            )
            if request := metadata.session_init:
                event["session_items"] = tuple(item.request.request_id for item in request.items)
            self.events.append(event)
            try:
                return execute(frame)
            finally:
                event = None

        def observe_prepare(*args: Any, **kwargs: Any) -> Any:
            states, batch = prepare(*args, **kwargs)
            if capture_prefill_inputs and event is not None and event["kind"] == "prefill":
                event["input_request_ids"] = list(batch.req_ids)
            return states, batch

        def observe_forward(
            input_ids: Any, positions: Any, indices: Any, metadata: Any, **kwargs: Any
        ) -> Any:
            if event is None:
                return forward(input_ids, positions, indices, metadata, **kwargs)
            graph = self.runtime.graph_manager
            before = dict(graph.replays) if graph is not None else {}
            result = forward(input_ids, positions, indices, metadata, **kwargs)
            after = graph.replays if graph is not None else {}
            changed = [mode for mode in after if after[mode] != before[mode]]
            num_tokens = len(input_ids)
            replay = {}
            padded = num_tokens
            if changed and changed[0] in ("TND", "BSND"):
                mode, padded = graph.last_prefill_replay
                replay[str(padded)] = after[mode] - before[mode]
            runtime_mode = "FULL" if changed else "NONE"
            if "piecewise_decode" in changed:
                runtime_mode = "PIECEWISE"
            event.update(
                runtime_mode=runtime_mode,
                rows=num_tokens,
                actual_tokens=num_tokens,
                padded_tokens=padded,
                gr_prefill_replay_delta=replay,
            )
            if capture_prefill_inputs and event["kind"] == "prefill":
                event.update(
                    input_ids=list(input_ids),
                    positions=list(positions),
                    input_ids_shape=[num_tokens],
                    positions_shape=[num_tokens],
                    attention={
                        "query_start_loc": list(metadata.query_start_loc),
                        "seq_lens": list(metadata.seq_lens),
                    },
                )
            return result

        self.execution.execute = observe_execute
        self.runtime._forward = observe_forward
        self.runtime.prepare_inputs = observe_prepare

    def finish(self) -> list[dict[str, Any]]:
        for owner, name, previous in self._originals:
            if previous is None:
                delattr(owner, name)
            else:
                setattr(owner, name, previous)
        return self.events
