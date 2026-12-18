# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""Test-only forward metadata/replay counters; no model-operator instrumentation."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch


def _trace_ints(values: Any) -> list[int]:
    # Packed Prefill passes device tensors. Snapshot the whole vector before
    # RPC so the trace never contains scalar tensors or NumPy scalars.
    return list(values.tolist() if hasattr(values, "tolist") else values)


class NPUV2BeamTrace:
    """Observe the real GR frame, eager input metadata and graph replay counters."""

    def __init__(
        self,
        runner: Any,
        *,
        capture_prefill_inputs: bool = False,
        capture_user_kv: bool = False,
        capture_scores: bool = False,
        reject_first_decode: bool = False,
    ) -> None:
        from vllm_gr.v1.beam.dispatch import GR_STAGE_OUTPUT_ATTR, GR_WORKER_RESULT_ATTR
        from vllm_gr.v1.beam.execution_batch import BeamBatchExecutionView

        self.runtime = runner
        self.execution = self.runtime.beam_execution
        self.reject_first_decode = reject_first_decode
        self.events: list[dict[str, Any]] = []
        capture_inputs = capture_prefill_inputs or capture_user_kv
        execute = self.execution.execute
        forward = self.runtime._forward
        prepare = self.runtime.prepare_inputs
        self._originals = [
            (self.execution, "execute", vars(self.execution).get("execute")),
            (self.runtime, "_forward", vars(self.runtime).get("_forward")),
            (self.runtime, "prepare_inputs", vars(self.runtime).get("prepare_inputs")),
        ]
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
                enforce_eager=runner.vllm_config.model_config.enforce_eager,
            )
            if request := metadata.session_init:
                event["session_items"] = tuple(item.request.request_id for item in request.items)
            if capture_user_kv:
                event["managed"] = metadata.user_kv_managed
                hits = metadata.user_kv_cached_tokens
                event["cached_tokens"] = list(hits) if hits is not None else None
                if view.kind == "prefill":
                    computed = {r.req_id: r.num_computed_tokens for r in frame.scheduled_new_reqs}
                    event["computed_by_request"] = computed
                    event["scheduled_by_request"] = dict(frame.num_scheduled_tokens)
                    event["reserved_pages"] = metadata.kv_blocks
                    if len(view.request_ids) == 1:
                        # The B=1 score recorder consumes the scalar cache evidence.
                        event["computed_tokens"] = computed[view.request_ids[0]]
                        event["user_kv_managed"] = metadata.user_kv_managed
                        event["user_kv_cached_tokens"] = hits[0] if hits is not None else None
            if capture_scores and view.stage_index:
                # Snapshot the preceding decision before Decode reuses its buffers.
                # Host reads synchronize, so keep them out of normal graph tests.
                state = self.execution.beams
                event["previous_beams"] = [
                    [
                        list(tokens) + [score]
                        for tokens, score, keep in zip(ids, scores, valid, strict=True)
                        if keep
                    ]
                    for ids, scores, valid in zip(
                        state.sequences.tolist(),
                        state.scores.tolist(),
                        state.valid_mask.tolist(),
                        strict=True,
                    )
                ]
            self.events.append(event)
            try:
                if (
                    reject_first_decode
                    and metadata.user_kv_managed
                    and view.decode_step == 0
                    and len(view.request_ids) == 2
                    and len(self.events) == 2
                    and self.events[0]["session_id"] == metadata.session_id
                ):
                    # Keep the live graph and its suffix bank intact. Only this
                    # dispatch sees a miss and follows the real rejection path.
                    with patch.object(
                        self.runtime.graph_manager, "_replay_decode", return_value=None
                    ) as miss:
                        result = execute(frame)
                    event["injected_misses"] = miss.call_count
                    return result
                return execute(frame)
            finally:
                event = None

        def observe_prepare(*args: Any, **kwargs: Any) -> Any:
            states, batch = prepare(*args, **kwargs)
            if capture_inputs and event is not None and event["kind"] == "prefill":
                event["input_request_ids"] = list(batch.req_ids)
                if capture_user_kv:
                    event["attention"] = {
                        "block_size": self.runtime.kv_cache.block_size,
                        "block_table": [list(row) for row in batch.block_tables],
                        "slot_mapping": _trace_ints(batch.slot_mapping),
                    }
            return states, batch

        def observe_forward(
            input_ids: Any, positions: Any, indices: Any, metadata: Any, **kwargs: Any
        ) -> Any:
            if event is None:
                return forward(input_ids, positions, indices, metadata, **kwargs)
            graph = self.runtime.graph_manager
            before = dict(graph.replays) if graph is not None else {}
            if capture_user_kv and graph is not None:
                full_before = dict(graph.decode_dispatches)
                misses_before = graph.misses
            result = forward(input_ids, positions, indices, metadata, **kwargs)
            after = graph.replays if graph is not None else {}
            changed = [mode for mode in after if after[mode] != before.get(mode, 0)]
            num_tokens = len(input_ids)
            replay = {}
            padded = num_tokens
            prefill_layout = None
            if changed and changed[0] in ("TND", "BSND", "BNSD"):
                prefill_layout, padded = graph.last_prefill_replay
                replay[str(padded)] = after[prefill_layout] - before[prefill_layout]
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
            if capture_scores and not capture_user_kv and event["kind"] == "prefill":
                event["prefill_layout"] = prefill_layout
            if capture_inputs and event["kind"] == "prefill":
                event.update(
                    input_ids=_trace_ints(input_ids),
                    positions=_trace_ints(positions),
                    input_ids_shape=[num_tokens],
                    positions_shape=[len(positions)],
                    prefill_layout=prefill_layout,
                )
                event.setdefault("attention", {}).update(
                    query_start_loc=list(metadata.query_start_loc),
                    seq_lens=list(metadata.seq_lens),
                )
            if capture_user_kv:
                event["beam_acl_replays"] = after.get("decode", 0) - before.get("decode", 0)
                if graph is not None:
                    event["misses"] = graph.misses - misses_before
                    event["full_by_shape"] = {
                        key: count - full_before.get(key, 0)
                        for key, count in graph.decode_dispatches.items()
                        if count != full_before.get(key, 0)
                    }
                if event["kind"] == "prefill":
                    event["logits_indices"] = list(indices)
                else:
                    event["prefix_lens"] = metadata.prefix_lens.detach().cpu().tolist()
                    event["prefix_blocks"] = [
                        list(row) for row in self.execution._prompt_block_rows
                    ]
            return result

        if reject_first_decode:
            sample = self.execution.sample

            def observe_sample() -> Any:
                output = sample()
                stage = self.events[-1]
                if stage["kind"] == "decode" and self.execution._rejected_stage is not None:
                    receipt = getattr(output, GR_WORKER_RESULT_ATTR)[stage["session_id"]]
                    terminal = receipt.terminal_result
                    stage["produced"] = receipt.produced_token_count
                    stage["sampled"] = output.sampled_token_ids
                    stage["terminal"] = (
                        terminal.failure.code if terminal is not None and terminal.failure else None
                    )
                    stage["partial_output"] = terminal is not None and terminal.output is not None
                return output

            self._originals.append((self.execution, "sample", vars(self.execution).get("sample")))
            self.execution.sample = observe_sample
        self.execution.execute = observe_execute
        self.runtime._forward = observe_forward
        self.runtime.prepare_inputs = observe_prepare

    def finish(self) -> list[dict[str, Any]]:
        for owner, name, previous in self._originals:
            if previous is None:
                delattr(owner, name)
            else:
                setattr(owner, name, previous)
        if self.reject_first_decode and self.events:
            receipt = self.execution.last_retirement
            if receipt is not None:
                self.events[-1]["retirement"] = [receipt.session_id, receipt.owner_generation]
            self.events[-1]["drained"] = (
                self.execution.session is None
                and self.execution.pending is None
                and self.execution._terminal_pending is None
                and self.execution.suffix is None
                and not self.execution.request_ids
            )
        return self.events


def check_user_kv_trace(
    events: list[dict[str, Any]],
    prompts: list[list[int]],
    hits: tuple[int, ...],
    *,
    managed: bool,
    width: int,
    label: str,
) -> list[list[int]]:
    """Verify the physical Prefill rows and return prompt pages in caller order."""
    assert [e["kind"] for e in events] == ["prefill", "decode", "decode"], label
    prefill = events[0]
    ids = list(prefill["request_ids"])
    native = prefill["input_request_ids"]
    assert len(ids) == len(set(ids)) == len(prompts) == len(hits), label
    assert sorted(ids) == sorted(native) and ids == list(prefill["session_items"]), label
    assert (
        set(prefill["computed_by_request"]) == set(prefill["scheduled_by_request"]) == set(ids)
    ), label
    for stage, event in enumerate(events):
        assert event["stage"] == stage and list(event["request_ids"]) == ids, label
        assert event["session_id"] == prefill["session_id"], label
        assert event["owner_generation"] == prefill["owner_generation"], label
        assert event["managed"] is managed, label
        assert event["cached_tokens"] == (list(hits) if managed else None), label
        assert event["runtime_mode"] == "FULL" and event["misses"] == 0, label

    total = sum(map(len, prompts)) - sum(hits)
    assert prefill["actual_tokens"] == prefill["padded_tokens"] == total, label
    assert prefill["prefill_layout"] == "TND", label
    assert prefill["gr_prefill_replay_delta"] == {str(total): 1}, label
    assert prefill["beam_acl_replays"] == 0 and not prefill["full_by_shape"], label
    attn = prefill["attention"]
    size = attn["block_size"]
    starts = attn["query_start_loc"]
    assert len(starts) == len(ids) + 1 and starts[0] == 0 and starts[-1] == total, label
    assert len(prefill["input_ids"]) == len(prefill["positions"]) == total, label
    assert len(attn["slot_mapping"]) == total, label
    assert len(attn["seq_lens"]) == len(attn["block_table"]) == len(ids), label
    pages = []
    used: set[int] = set()
    for row, (rid, prompt, hit) in enumerate(zip(ids, prompts, hits, strict=True)):
        context = f"{label} row={row} request={rid}"
        i = native.index(rid)
        start, end = starts[i : i + 2]
        assert prefill["computed_by_request"][rid] == hit and hit % size == 0, context
        assert end - start == prefill["scheduled_by_request"][rid] == len(prompt) - hit, context
        assert attn["seq_lens"][i] == len(prompt), context
        assert prefill["input_ids"][start:end] == prompt[hit:], context
        assert prefill["positions"][start:end] == list(range(hit, len(prompt))), context
        assert prefill["logits_indices"][row] == end - 1, context
        blocks = attn["block_table"][i]
        assert len(blocks) == (len(prompt) + size - 1) // size, context
        assert blocks == list(prefill["reserved_pages"][row][: len(blocks)]), context
        # These fixtures use different salts and histories, so no pages are shared.
        assert all(b > 0 for b in blocks) and len(set(blocks)) == len(blocks), context
        assert used.isdisjoint(blocks), context
        used.update(blocks)
        assert attn["slot_mapping"][start:end] == [
            blocks[p // size] * size + p % size for p in range(hit, len(prompt))
        ], context
        pages.append(blocks)
    for decode in events[1:]:
        assert decode["rows"] == len(ids) * width, label
        assert decode["beam_acl_replays"] == 1, label
        assert decode["full_by_shape"] == {f"{len(ids)}:{width}": 1}, label
        assert decode["prefix_lens"] == list(map(len, prompts)), label
        assert decode["prefix_blocks"] == pages, label
    return pages
