# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compare startup-captured hybrid Beam forwards with eager execution."""

from __future__ import annotations

import os
import subprocess
import sys
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest

from tests.e2e.test_qwen35_hybrid_prefill_gpu import _engine_args
from tests.helpers.beam_decode_replay import check_decode_replay, record_decode_graphs

if TYPE_CHECKING:
    import torch

pytestmark = [pytest.mark.gpu_test, pytest.mark.model_test, pytest.mark.slow, pytest.mark.l3]


def _graph_engine(
    model_env: str,
    width: int | tuple[int, int, int],
    sizes: list[int],
    steps: int,
    mode: str = "NONE",
    *,
    decode_graph_widths: list[int] | None = None,
    gdn_prefill_backend: str | None = None,
) -> Any:
    from vllm_gr.entrypoints.gr import GRLLM

    args = _engine_args(model_env)
    args.update(
        enforce_eager=False,
        compilation_config={"mode": 0, "cudagraph_mode": mode},
        max_num_seqs=max(sizes),
    )
    if gdn_prefill_backend is not None:
        args["additional_config"] = {
            **args.get("additional_config", {}),
            "gdn_prefill_backend": gdn_prefill_backend,
        }
    if mode != "NONE":
        # Bucket 256 fits two prompts but exceeds a single request's context.
        # This exercises same-bucket PIECEWISE fallback without hiding a graph.
        args.update(max_model_len=192, max_num_batched_tokens=384)
    if isinstance(width, tuple):
        if model_env == "VLLM_GR_QWEN35_MODEL":
            # Exercise graph memory profiling on Dense. MoE keeps its explicit KV budget.
            del args["kv_cache_memory_bytes"]
            args.update(gpu_memory_utilization=0.35, enable_extensible_kv_cache=False)
        widths, candidates, result = list(width), [width[0], 4, 4], 8
    else:
        widths, candidates, result = [width], [width], None
    return GRLLM(
        **args,
        attention_config={"backend": "CUSTOM"},
        gr=dict(
            constraint_mode="none",
            beam_width=widths,
            candidate_width=candidates,
            result_width=result,
            beam_batch_sizes=sizes,
            max_decode_steps=steps,
            prefix_policy="off",
            prefill_graph_enabled=mode != "NONE",
            prefill_token_buckets=[1, 2, 128, 256],
            beam_graph_enabled=True,
            decode_graph_widths=decode_graph_widths,
            worker_decision=True,
            dense_prefill="off",
        ),
    )


def _check_replay(
    model_env: str,
    *,
    budgets: tuple[int, ...] = (8, 2, 6, 1, 7, 3, 8, 5, 4),
    schedule: tuple[int, int, int] | None = None,
    fallback: tuple[int, int] | None = None,
    decode_graph_widths: list[int] | None = None,
) -> None:
    import torch

    from vllm_gr.sampling_params import BeamSearchParams
    from vllm_gr.v1.worker.cuda.v2 import gpu_beam_stage_runner_v2 as runner

    width = max(schedule) if schedule else 4
    lengths = (31, 63, 2, 128) if schedule else (577, 2, 128, 31)
    prompts = [
        {"prompt_token_ids": list(range(start, start + length))}
        for start, length in zip((1000, 2000, 3000, 4000), lengths, strict=True)
    ]
    sizes = [1, 2, 4] if schedule else [1, 2, 3, 4]
    with (
        record_decode_graphs(fallback) as graphs,
        _graph_engine(
            model_env,
            schedule or width,
            sizes,
            3 if schedule else max(budgets),
            "FULL_AND_PIECEWISE" if schedule else "NONE",
            decode_graph_widths=decode_graph_widths,
        ) as llm,
    ):
        ready = llm.llm_engine.collective_rpc("get_gr_worker_readiness")[0]["graph"]
        captured = {
            (b, w, 0)
            for b in sizes
            for w in (width, *(decode_graph_widths or ()))
            if (b, w) != fallback
        }
        assert set(graphs) == {tuple(key) for key in ready["captured"]} == captured
        assert len({id(graph) for graph in graphs.values()}) == len(graphs)
        assert ready["fallback"] == (
            {str(fallback[0]): "capture_unsupported"} if fallback and fallback[1] == width else {}
        )
        assert ready["fallback_shapes"] == (
            {f"{fallback[0]}x{fallback[1]}": "capture_unsupported"} if fallback else {}
        )

        def compare(
            size: int,
            budget: int,
            widths: tuple[int, ...] | None = None,
            candidates: tuple[int, ...] | None = None,
            *,
            capture_step: int | None = None,
        ) -> list[Any]:
            retained = widths or (schedule[:budget] if schedule else (width,) * budget)
            params = BeamSearchParams(
                beam_width=width,
                max_tokens=budget,
                temperature=1.0,
                ignore_eos=True,
                dynamic_beam_widths=list(widths) if widths else None,
                per_parent_beam_widths=list(candidates) if candidates else None,
            )

            def search(mode: str = "full") -> list[Any]:
                rows = llm.beam_search(prompts[:size], params, output_mode=mode, use_tqdm=False)
                assert len(rows) == size
                outputs = []
                for row in rows:
                    assert len(row.sequences) == (8 if schedule else width)
                    beams = []
                    for seq in row.sequences:
                        if mode == "compact":
                            tokens = [*row.prompt_token_ids, *seq.token_ids]
                            score = seq.cumulative_logprob
                        else:
                            tokens, score = seq.tokens, seq.cum_logprob
                        beams.append((tokens, score, seq.finish_reason, seq.stop_reason))
                    outputs.append(beams)
                return outputs

            with check_decode_replay(
                size, retained, budget, graphs, capture_step=capture_step
            ) as observed:
                actual = search()
            # Only bypass replay. Keep the same Prefill, LM head and selection.
            with (
                patch.object(runner, "should_replay_decode_graph_v2", return_value=False),
                check_decode_replay(size, retained, budget, None) as reference,
            ):
                assert actual == search(), (size, retained)
            for step, (x, y) in enumerate(zip(observed, reference, strict=True)):
                assert x.dtype == y.dtype and torch.equal(
                    x.view(torch.uint8), y.view(torch.uint8)
                ), (size, retained, step)
            if schedule and size == 2:
                with check_decode_replay(size, retained, budget, graphs):
                    assert actual == search("compact")
            return actual

        if not schedule:
            # Repeat the longest budget with different inputs after reusing every slot.
            for budget in budgets:
                prompts = prompts[1:] + prompts[:1]
                for size in (4, 1, 3, 2):
                    compare(size, budget)
        elif fallback:
            compare(2, 3)  # Shrink from 20 to 8 and read history at the smaller width.
            # A refusal for (2, 4) must not disable (2, 16) or (1, 4).
            for size in (2, 1):
                compare(size, 3, (4, 16, 8), (4, 4, 4))
        else:
            for size in (4, 1, 2, 4):
                compare(size, 3)
            # Capture (1, 8) with history, then reuse it from Decode 0.
            # It has the same row count as (2, 4) but different KV and GDN views.
            compare(1, 3, (4, 8, 8), (4, 4, 4), capture_step=1)
            compare(1, 3, (8, 8, 8), (8, 4, 4))
            assert graphs[1, 8, 0] is not graphs[2, 4, 0]
            compare(2, 3, (16, 16, 16), (16, 4, 2))
            # Grow the overflow workspace past the prewarmed K=4, then reuse
            # it at the smaller K with the same inputs and graph objects.
            before = compare(2, 3, (4, 16, 8), (4, 4, 6))
            compare(2, 3, (4, 16, 8), (4, 4, 8))
            assert compare(2, 3, (4, 16, 8), (4, 4, 6)) == before
            compare(2, 2)
            compare(2, 1, (16,), (16,))


def _check_prefill_replay(
    model_env: str,
    mode: str,
    *,
    steps: int = 3,
    gdn_prefill_backend: str | None = None,
) -> None:
    """Vary boundaries on the same graph, with an equally padded eager control."""
    import torch
    from vllm import envs
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
    from vllm.config import CUDAGraphMode as Mode
    from vllm.platforms import current_platform
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor as Desc

    from vllm_gr.sampling_params import BeamSearchParams
    from vllm_gr.v1.worker.cuda.v2.gpu_beam_stage_runner_v2 import CudaStageHooksV2

    width = 4
    with (
        record_decode_graphs() as decode,
        _graph_engine(
            model_env, width, [1, 2], steps, mode, gdn_prefill_backend=gdn_prefill_backend
        ) as llm,
    ):
        worker = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker
        runner = worker.model_runner
        manager = runner.cudagraph_manager
        mapping = runner._gr_beam_kv_cache_mapping
        layers = runner.compilation_config.static_forward_context
        # The test checkpoints have four-tap BF16 convolution and 128-dim
        # heads. Check the native backend independently of GR admission.
        gdn = [e for e in mapping.layers if e.kv_cache_group_id != mapping.full_attention_group_id]
        backends = {layers[e.layer_name].gdn_prefill_backend for e in gdn}
        if gdn_prefill_backend is not None:
            assert backends == {gdn_prefill_backend}
        full = (
            mode in ("FULL", "FULL_AND_PIECEWISE")
            and not envs.VLLM_BATCH_INVARIANT
            and hasattr(torch.ops._C, "gdn_prefill_conv")
            and bool(backends)
            and backends <= {"flashinfer", "triton"}
        )
        allow_full_padding = backends == {"triton"} or not current_platform.is_device_capability(90)
        assert not manager.full_capture_failures
        full_shapes = {(1, 1), (1, 2), (2, 2), (1, 128), (2, 128), (2, 256)} if full else set()
        assert set(manager.graphs) == {Desc(Mode.FULL, c, b) for b, c in full_shapes}
        if full and "triton" in backends:
            assert manager._gdn_state is not None
            assert manager._gdn_state.chunk_indices is not None
            assert manager._gdn_state.chunk_offsets is not None
        else:
            assert manager._gdn_state is None or (
                manager._gdn_state.chunk_indices is None
                and manager._gdn_state.chunk_offsets is None
            )
        assert set(decode) == ({(1, width, 0), (2, width, 0)} if steps > 1 else set())
        wrapper = manager.breakable_cg_runner
        entries = wrapper.entries if wrapper is not None else {}
        captures = {key.num_tokens: entry.capture for key, entry in entries.items()}
        assert set(captures) == (set() if mode == "FULL" else {1, 2, 128, 256})
        assert all(c.num_graphs > 0 and c.num_eager_breaks > 0 for c in captures.values())
        launches: list[Any] = []
        state: list[torch.Tensor] = []
        prefill = CudaStageHooksV2.prefill_logits

        def record(hooks: Any, original: Any, output: Any, *args: Any, **kwargs: Any) -> Any:
            result = prefill(hooks, original, output, *args, **kwargs)
            for layer in gdn:
                group = layer.kv_cache_group_id
                cache = layers[layer.layer_name].kv_cache
                slots: set[int] = set()
                for req in output.scheduled_new_reqs:
                    (slot,) = req.block_ids[group]
                    assert slot > 0 and slot not in slots
                    slots.add(slot)
                    state.extend(x[slot].clone() for x in cache)
            return result

        def track(replay: Any) -> Any:
            def launch(graph: Any) -> None:
                replay(graph)
                if graph in manager.graphs.values() or graph in captures.values():
                    launches.append(graph)

            return launch

        def run(lengths: tuple[int, ...], budget: int) -> tuple[Any, list[torch.Tensor]]:
            prompts = [
                {"prompt_token_ids": list(range(1000 * row, 1000 * row + length))}
                for row, length in enumerate(lengths, start=1)
            ]
            params = BeamSearchParams(
                beam_width=width, max_tokens=budget, temperature=1.0, ignore_eos=True
            )
            launches.clear()
            state.clear()
            with (
                patch.object(CudaStageHooksV2, "prefill_logits", record),
                patch.object(
                    torch.cuda.CUDAGraph,
                    "capture_begin",
                    side_effect=AssertionError("online capture"),
                ),
                check_decode_replay(len(lengths), width, budget, decode) as logits,
                patch.object(torch.cuda.CUDAGraph, "replay", track(torch.cuda.CUDAGraph.replay)),
                patch.object(
                    BreakableCUDAGraphCapture, "replay", track(BreakableCUDAGraphCapture.replay)
                ),
            ):
                rows = llm.beam_search(prompts, params, output_mode="full", use_tqdm=False)
            assert state and len(rows) == len(prompts)
            assert torch.stack([torch.isfinite(x).all() for x in state]).all()
            return [[(s.tokens, s.cum_logprob) for s in r.sequences] for r in rows], logits + state

        # Observe dispatch as well as the replay objects. A miss must use
        # the original length, including a FULL-only miss within the grid.
        dispatch = manager.dispatch
        descriptors: list[Desc] = []

        def observe_dispatch(*args: Any, **kwargs: Any) -> Any:
            desc = dispatch(*args, **kwargs)
            descriptors.append(desc)
            return desc

        # Keep controls out of the replay sequence. Exercise heavily padded
        # replays immediately after full buckets (127, 1) -> (2, 1), (128,) -> (3,)
        # and (128, 128) -> (128, 1). In combined mode the final batches switch
        # FULL -> PIECEWISE -> FULL at bucket 256.
        observed_batches = []
        for lengths, budget, bucket in (
            ((1,), 1, 1),
            ((1, 1), steps, 2),
            ((127, 1), steps, 128),
            ((2, 1), steps, 128),
            ((63, 64), 1, 128),
            ((1, 126), steps, 128),
            ((128,), steps, 128),
            ((3,), steps, 128),
            ((128, 129), 1, None),
            ((1, 127), steps, 128),
            ((128, 128), steps, 256),
            ((128, 1), steps, 256),
            ((129,), steps, 256),
            ((127, 129), steps, 256),
        ):
            batch, tokens = len(lengths), sum(lengths)
            expected = Desc(Mode.NONE, tokens, batch)
            graphs = []
            if bucket is not None:
                if (batch, bucket) in full_shapes and (tokens == bucket or allow_full_padding):
                    expected = Desc(Mode.FULL, bucket, batch)
                    graphs = [manager.graphs[expected]]
                elif bucket in captures:
                    expected = Desc(Mode.PIECEWISE, bucket, None)
                    graphs = [captures[bucket]]
            descriptors.clear()
            with patch.object(manager, "dispatch", observe_dispatch):
                actual, observed = run(lengths, budget)
            assert descriptors == [expected], lengths
            assert launches == graphs, lengths
            control = Desc(Mode.NONE, expected.num_tokens, batch)
            observed_batches.append((lengths, budget, control, actual, observed))

        for lengths, budget, control, actual, observed in observed_batches:
            with patch.object(manager, "dispatch", return_value=control):
                reference, eager = run(lengths, budget)
            assert not launches and actual == reference, lengths
            for x, y in zip(observed, eager, strict=True):
                assert torch.equal(
                    x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)
                ), lengths
        assert len(entries) == len(captures)


@pytest.mark.parametrize(  # type: ignore[misc]
    ("model_env", "scenario"),
    [
        ("VLLM_GR_QWEN35_MODEL", "replay"),
        ("VLLM_GR_QWEN35_MODEL", "dynamic"),
        ("VLLM_GR_QWEN35_MODEL", "dynamic_fallback"),
        ("VLLM_GR_QWEN35_MODEL", "FULL_AND_PIECEWISE"),
        ("VLLM_GR_QWEN35_MODEL", "FULL_AND_PIECEWISE_TRITON"),
        ("VLLM_GR_QWEN35_MODEL", "FULL"),
        ("VLLM_GR_QWEN35_MODEL", "PIECEWISE"),
        ("VLLM_GR_QWEN35_MODEL", "prefill_only"),
        ("VLLM_GR_QWEN35_MOE_MODEL", "replay"),
        ("VLLM_GR_QWEN35_MOE_MODEL", "dynamic"),
        ("VLLM_GR_QWEN35_MOE_MODEL", "FULL_AND_PIECEWISE"),
        ("VLLM_GR_QWEN35_MODEL", "zero_history_fallback"),
    ],
)
@pytest.mark.timeout(900)  # type: ignore[misc]
def test_qwen35_hybrid_graph(model_env: str, scenario: str) -> None:
    if not os.environ.get(model_env):
        pytest.skip(f"Set {model_env} to the local Qwen3.5 checkpoint")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("Qwen3.5 hybrid Beam requires CUDA")
    subprocess.run(
        [sys.executable, "-m", "tests.e2e.test_qwen35_hybrid_graph_gpu", model_env, scenario],
        env={**os.environ, "VLLM_ENABLE_V1_MULTIPROCESSING": "0"},
        check=True,
        timeout=840,
    )


if __name__ == "__main__":
    if sys.argv[2] == "replay":
        _check_replay(sys.argv[1])
    elif sys.argv[2] in (
        "FULL_AND_PIECEWISE",
        "FULL_AND_PIECEWISE_TRITON",
        "FULL",
        "PIECEWISE",
        "prefill_only",
    ):
        os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "1"
        if sys.argv[2] == "prefill_only":
            _check_prefill_replay(sys.argv[1], "FULL_AND_PIECEWISE", steps=1)
        elif sys.argv[2] == "FULL_AND_PIECEWISE_TRITON":
            _check_prefill_replay(sys.argv[1], "FULL_AND_PIECEWISE", gdn_prefill_backend="triton")
        else:
            _check_prefill_replay(sys.argv[1], sys.argv[2])
    elif sys.argv[2] in ("dynamic", "dynamic_fallback"):
        os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "1"
        if sys.argv[2] == "dynamic":
            _check_replay(sys.argv[1], schedule=(4, 16, 8), decode_graph_widths=[4])
        else:
            _check_replay(
                sys.argv[1], schedule=(20, 8, 16), decode_graph_widths=[4, 8, 16], fallback=(2, 4)
            )
    elif sys.argv[2] == "zero_history_fallback":
        # The two-token deployment has no history storage, even at capture.
        _check_replay(sys.argv[1], budgets=(2, 1, 2), fallback=(2, 4))
    else:
        raise ValueError(f"Unknown scenario: {sys.argv[2]}")
