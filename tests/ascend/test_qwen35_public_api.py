# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Public single-request Qwen3.5 Dense regression on Ascend."""

from typing import Any
from unittest.mock import patch

import pytest
import torch

from tests.ascend import qwen35_model as qwen

pytestmark = [pytest.mark.l3, pytest.mark.npu_test, pytest.mark.model_test]


def _reject_d2(llm: Any, params: Any, *, after_replay: bool) -> None:
    from vllm.inputs import tokens_input

    from vllm_gr.entrypoints.beam_search.exceptions import BeamSearchEngineError
    from vllm_gr.platforms.npu.attention import BeamDecodeMetadata
    from vllm_gr.platforms.npu.qwen35.graph import Qwen35Graphs
    from vllm_gr.v1.worker.model_runner_contracts import UserKVGraphReplayRejected

    replay = Qwen35Graphs.replay
    interrupted: list[Any] = []

    def reject(graph: Any, ids: Any, positions: Any, metadata: Any, **kwargs: Any) -> Any:
        if isinstance(metadata, BeamDecodeMetadata) and metadata.decode_step == 1:
            assert graph.expect == 1
            assert all(m.state is not None and m.parents is not None for m in graph.layers)
            if after_replay:
                replay(graph, ids, positions, metadata, **kwargs)
                torch.npu.synchronize()
            interrupted.append(graph)
            raise UserKVGraphReplayRejected("injected D2 rejection")
        return replay(graph, ids, positions, metadata, **kwargs)

    with (
        patch.object(Qwen35Graphs, "replay", reject),
        pytest.raises(BeamSearchEngineError, match="injected D2 rejection") as error,
    ):
        llm.beam_search([tokens_input(qwen.video_prompt(41))], params, output_mode="compact")
    assert error.value.failure.code == "user_kv_replay_rejected"
    (graph,) = interrupted
    execution = graph.runner.beam_execution
    assert execution.session is execution.suffix is None and graph.expect == -1
    assert all(m.state is m.parents is m.delta_step is None for m in graph.layers)


def _run(graph: bool) -> None:
    from vllm.config import CompilationMode, CUDAGraphMode
    from vllm.inputs import tokens_input

    from vllm_gr import GRLLM
    from vllm_gr.entrypoints.beam_search.exceptions import BeamSearchRequestError
    from vllm_gr.sampling_params import BeamSearchParams

    options, request = qwen.video_options(graph)
    prompt = qwen.video_prompt(42)
    params = BeamSearchParams(**request)
    with GRLLM(kv_cache_memory_bytes=1024**3, **options) as llm:
        compilation = llm.llm_engine.vllm_config.compilation_config
        assert compilation.mode == CompilationMode.NONE
        assert compilation.cudagraph_mode == CUDAGraphMode.NONE
        (readiness,) = llm.collective_rpc("get_gr_worker_readiness")
        assert readiness["ready"]
        assert {impl["decode_mode"] for impl in readiness["attention_implementations"]} == {"fia"}
        (before,) = llm.collective_rpc("get_gr_beam_graph_runtime_stats")
        if graph:
            with pytest.raises(
                BeamSearchRequestError, match=f"requires exactly {qwen.PROMPT_TOKENS} prompt tokens"
            ):
                llm.beam_search([tokens_input(prompt[:-1])], params, output_mode="compact")
            (rejected,) = llm.collective_rpc("get_gr_beam_graph_runtime_stats")
            for key in ("replays", "misses", "fallbacks", "next_step"):
                assert rejected[key] == before[key]
            # Every captured stage must own its buffers across cache eviction.
            torch.npu.empty_cache()
        # Compare the same prompt before and after a different session fails at D2.
        (compact,) = llm.beam_search([tokens_input(prompt.copy())], params, output_mode="compact")
        rows = qwen.ranked_rows(compact, request["beam_width"])
        (before_full,) = llm.collective_rpc("get_gr_beam_graph_runtime_stats")
        qwen.check_dispatch(before, before_full, graph=graph)
        if graph:
            d1, d2 = before_full["step_replays"]
            _reject_d2(llm, params, after_replay=False)
            (before_full,) = llm.collective_rpc("get_gr_beam_graph_runtime_stats")
            assert before_full["step_replays"] == [d1 + 1, d2]
        (full,) = llm.beam_search([tokens_input(prompt.copy())], params, output_mode="full")
        assert rows == [(tuple(s.tokens[len(prompt) :]), s.cum_logprob) for s in full.sequences]
        (after,) = llm.collective_rpc("get_gr_beam_graph_runtime_stats")
        qwen.check_dispatch(before_full, after, graph=graph)
        if graph:
            d1, d2 = after["step_replays"]
            _reject_d2(llm, params, after_replay=True)
            (failed,) = llm.collective_rpc("get_gr_beam_graph_runtime_stats")
            assert failed["step_replays"] == [d1 + 1, d2 + 1]
            (retry,) = llm.beam_search([tokens_input(prompt.copy())], params, output_mode="compact")
            assert rows == qwen.ranked_rows(retry, request["beam_width"])
            (after,) = llm.collective_rpc("get_gr_beam_graph_runtime_stats")
            qwen.check_dispatch(failed, after, graph=True)
        if not graph:
            for status in (before, after):
                assert status["mode"] == "eager" and not status["any_graph_captured"]
                assert not status["captured_shapes"] and not status.get("prefill_shapes")
                assert not status.get("gr_prefill_captures") and not status.get(
                    "piecewise_decode_shape"
                )
                assert status["full_dispatches"] == status["fallbacks"] == 0
            return
        assert after["decode_mode"] == "fia"
        (shape,) = after["prefill_shapes"]
        assert tuple(shape) == ("TND", len(prompt) + 1, 0)
        prefill = after["capture_stats"]["prefill"]
        assert prefill["gdn_layers"] == 18
        assert prefill["z_overlap_calls"] == prefill["layout_calls"] > 0
        assert prefill["native_conv_calls"] + prefill["direct_conv_calls"] > 0
        for stage in ("prefill", "decode0", "decode1"):
            calls = after["capture_stats"][stage]
            assert calls["native_fia_calls"] > 0
            if stage != "prefill":
                assert calls["direct_conv_calls"] > 0


@pytest.mark.parametrize("graph", [False, True], ids=["eager", "graph"])  # type: ignore[misc]
def test_qwen35_text_beam(graph: bool) -> None:
    qwen.require_model()
    if graph:
        # The replay override must run in the same process as the worker.
        qwen.run_isolated(__file__)
    else:
        _run(False)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run graph recovery checks without -O")
    _run(True)
