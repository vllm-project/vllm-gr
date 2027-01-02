# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Public single-request Qwen3.5 Dense regression on Ascend."""

import pytest

from tests.ascend import qwen35_model as qwen

pytestmark = [pytest.mark.l3, pytest.mark.npu_test, pytest.mark.model_test]


@pytest.mark.parametrize(  # type: ignore[misc]
    "graph", [pytest.param(False, id="eager")]
)
def test_qwen35_text_beam(graph: bool) -> None:
    qwen.require_model()
    from vllm.config import CompilationMode, CUDAGraphMode
    from vllm.inputs import tokens_input

    from vllm_gr import GRLLM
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
        compact = llm.beam_search([tokens_input(prompt.copy())], params, output_mode="compact")[0]
        full = llm.beam_search([tokens_input(prompt.copy())], params, output_mode="full")[0]
        rows = qwen.ranked_rows(compact, request["beam_width"])
        assert rows == [(tuple(s.tokens[len(prompt) :]), s.cum_logprob) for s in full.sequences]
        (after,) = llm.collective_rpc("get_gr_beam_graph_runtime_stats")
        for status in (before, after):
            assert status["mode"] == "eager"
            assert not status["any_graph_captured"]
            assert not status["captured_shapes"]
            assert not status.get("prefill_shapes") and not status.get("gr_prefill_captures")
            assert not status.get("piecewise_decode_shape")
            assert status["full_dispatches"] == status["fallbacks"] == 0
        start, end = before["eager_gdn_stats"], after["eager_gdn_stats"]
        layers = end["gdn_layers"]
        assert layers == start["gdn_layers"] > 0
        # Each request executes one Prefill and two incremental Decode steps.
        assert end["native_conv_calls"] - start["native_conv_calls"] == 6 * layers
        assert end["delta_calls"] - start["delta_calls"] == 4 * layers
