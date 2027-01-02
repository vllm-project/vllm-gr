# mypy: disable-error-code="no-untyped-def,no-untyped-call"
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Opt-in real-model smoke: random tiny Llama, no downloads or business data.

Run in a fresh process with VLLM_GR_RUN_MODEL_SMOKE=1 and
VLLM_ENABLE_V1_MULTIPROCESSING=0. This is execution correctness, not accuracy.
"""

import os

import pytest
import torch

from tests.helpers.tiny_beam import assert_request_released, model_runner

pytestmark = pytest.mark.skipif(
    os.getenv("VLLM_GR_RUN_MODEL_SMOKE") != "1" or not torch.cuda.is_available(),
    reason="opt-in CUDA model smoke",
)


def test_tiny_model_dynamic_decode(tiny_beam_engine):
    from vllm.inputs import tokens_input

    from vllm_gr.sampling_params import BeamSearchParams

    llm, _ = tiny_beam_engine
    legal = {(1, 2, 0), (1, 2, 1), (1, 4, 3), (3, 5, 1), (3, 5, 4)}
    runner = model_runner(llm)
    graph = runner._beam_decode_graph
    expected_shapes = (
        {(shape.batch_size, shape.beam_width) for shape in graph._bindings}
        if graph is not None
        else set()
    )
    prior_captures = (
        {
            shape: id(next(iter(entries.values())).cudagraph)
            for shape, entries in graph._registries.items()
            if entries
        }
        if graph is not None
        else {}
    )
    # The CPU oracle only submits batches of one or two.
    assert (4, 3) not in expected_shapes
    for batch in (1, 2, 4, 1):
        prompts = [tokens_input([1, 4, 2] + [3] * i) for i in range(batch)]
        for widths in ([4, 2, 1], [1, 3, 4], [3, 3, 2], [4, 4, 4]):
            params = BeamSearchParams(
                beam_width=4,
                dynamic_beam_widths=widths,
                result_width=min(2, widths[-1]),
                max_tokens=3,
                ignore_eos=True,
                temperature=0.0,
            )
            outputs = llm.beam_search(prompts, params, output_mode="full")
            assert_request_released(llm)
            graph = runner._beam_decode_graph
            expected_shapes.update((batch, width) for width in widths[:-1])
            assert {
                (shape.batch_size, shape.beam_width) for shape in graph._bindings
            } == expected_shapes
            captures = {
                shape: id(next(iter(entries.values())).cudagraph)
                for shape, entries in graph._registries.items()
                if entries
            }
            if batch == 4 and widths == [1, 3, 4]:
                assert [4, 3, 0] in graph.captured_shapes()
            for shape, graph_id in prior_captures.items():
                assert captures[shape] == graph_id
            prior_captures = captures
            repeated = llm.beam_search(prompts, params, output_mode="full")
            assert_request_released(llm)
            assert captures == {
                shape: id(next(iter(entries.values())).cudagraph)
                for shape, entries in graph._registries.items()
                if entries
            }
            assert [[tuple(s.tokens) for s in out.sequences] for out in repeated] == [
                [tuple(s.tokens) for s in out.sequences] for out in outputs
            ]
            assert len(outputs) == batch
            for output in outputs:
                sequences = [tuple(sequence.tokens[-3:]) for sequence in output.sequences]
                assert 1 <= len(sequences) <= params.result_width
                assert len(set(sequences)) == len(sequences)
                assert set(sequences) <= legal
