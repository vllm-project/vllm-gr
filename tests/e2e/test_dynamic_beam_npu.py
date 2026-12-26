# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc,no-untyped-call"
"""Bounded full-model dynamic Beam regression, including actual FULL replay.

Run with VLLM_GR_TEST_MODEL and pytest --run-slow on an NPU worker. A usable
NPU without the required Beam operators is a failure, not a skipped check.
"""

from __future__ import annotations

import math
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.helpers.npu import require_npu
from tests.helpers.onerec_npu import BEGIN_TOKEN as _BEGIN_TOKEN
from tests.helpers.onerec_npu import END_TOKEN as _END_TOKEN
from tests.helpers.onerec_npu import assert_batch_equal as _assert_batch_equal
from tests.helpers.onerec_npu import (
    build_constraint_artifact as _build_constraint_artifact,
)
from tests.helpers.onerec_npu import prompt_tokens as _prompt_tokens
from tests.helpers.paths import REPO_ROOT

require_npu(allow_module_level=True)

from tests.e2e.npu_beam_diagnostics import NPUV2BeamTrace  # noqa: E402
from vllm_gr.platforms.npu.backend.ops.xllm import xattention  # noqa: E402

assert xattention.is_available(), "NPU XAttention operators are required"

pytestmark = pytest.mark.npu_test

_WIDTH = 32
_SCHEDULES = (None, (32, 32, 32), (32, 16, 8), (8, 16, 32))


class DynamicBeamTestWorkerExtension:
    """Observe native Beam replay and per-shape storage across width changes."""

    model_runner: Any

    def dynamic_beam_trace_start(self) -> None:
        self._dynamic_beam_trace = NPUV2BeamTrace(self.model_runner)

    def dynamic_beam_trace_stop(self) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = self._dynamic_beam_trace.finish()
        return events

    def dynamic_beam_graph_signature(self) -> list[tuple[int, int, int, int]]:
        return sorted(
            (batch, width, id(entry.graph), entry.suffix_bank.storage.data_ptr())
            for (batch, width), entry in self.model_runner.graph_manager.decode.items()
        )


def _run_case(
    llm: Any,
    tokenizer: Any,
    prompts: list[list[int]],
    legal: set[tuple[int, int, int]],
    schedule: tuple[int, ...] | None,
    result_width: int | None,
    *,
    graph: bool,
    full_stages: tuple[int, ...] | None = None,
    fallback_count: int | None = None,
) -> list[Any]:
    from vllm.inputs import tokens_input

    from vllm_gr.sampling_params import BeamSearchParams

    widths = schedule or (_WIDTH,) * 3
    returned = widths[-1] if result_width is None else result_width
    before = llm.collective_rpc("get_gr_beam_graph_runtime_stats")[0]
    llm.collective_rpc("dynamic_beam_trace_start")
    try:
        outputs: list[Any] = llm.beam_search(
            [
                tokens_input(prompt, cache_salt=f"{schedule}-{result_width}-{row}")
                for row, prompt in enumerate(prompts)
            ],
            BeamSearchParams(
                beam_width=_WIDTH,
                max_tokens=5,
                begin_token=_BEGIN_TOKEN,
                end_token=_END_TOKEN,
                ignore_eos=True,
                temperature=0.0,
                dynamic_beam_widths=None if schedule is None else list(schedule),
                result_width=result_width,
            ),
            output_mode="full",
        )
    finally:
        events = llm.collective_rpc("dynamic_beam_trace_stop")[0]
    assert [event["stage"] for event in events] == [0, 1, 2], events
    assert [event["input_width"] for event in events] == [1, widths[0], widths[1]], events
    assert [event["output_width"] for event in events] == list(widths), events
    assert [event["candidate_top_k"] for event in events] == list(widths), events
    assert [event["rows"] for event in events] == [
        sum(len(prompt) + 1 for prompt in prompts),
        len(prompts) * widths[0],
        len(prompts) * widths[1],
    ], events
    expected_dynamic = widths != (_WIDTH,) * 3 or result_width is not None
    assert all(event["dynamic_state"] == expected_dynamic for event in events[1:]), events
    after = llm.collective_rpc("get_gr_beam_graph_runtime_stats")[0]
    expected_full = ((1, 2) if graph else ()) if full_stages is None else full_stages
    assert after["full_dispatches"] - before["full_dispatches"] == len(expected_full)
    if graph:
        for stage in (1, 2):
            assert (events[stage]["runtime_mode"] == "FULL") == (stage in expected_full), events
        expected_fallbacks = 2 - len(expected_full) if fallback_count is None else fallback_count
        assert after["fallbacks"] - before["fallbacks"] == expected_fallbacks, after
    begin = tokenizer.convert_tokens_to_ids(_BEGIN_TOKEN)
    end = tokenizer.convert_tokens_to_ids(_END_TOKEN)
    assert len(outputs) == len(prompts)
    for prompt, output in zip(prompts, outputs, strict=True):
        assert len(output.sequences) == returned
        suffixes = []
        scores = []
        for sequence in output.sequences:
            assert list(sequence.tokens[: len(prompt)]) == prompt
            suffix = list(sequence.tokens[len(prompt) :])
            assert len(suffix) == 5 and suffix[0] == begin and suffix[-1] == end
            assert tuple(suffix[1:-1]) in legal
            assert math.isfinite(sequence.cum_logprob)
            scores.append(float(sequence.cum_logprob))
            suffixes.append(tuple(suffix))
        assert len(set(suffixes)) == returned
        assert scores == sorted(scores, reverse=True)
    assert not llm.llm_engine.has_unfinished_requests()
    assert llm.reset_prefix_cache(), "dynamic Beam did not release request resources"
    print(
        f"Dynamic Beam: graph={graph}, schedule={schedule}, result={returned}, trace={events}",
        flush=True,
    )
    return outputs


def _run_regression(work_dir: Path) -> None:
    from tests.helpers.gr_config import npu_dynamic_engine_args
    from vllm_gr.entrypoints.gr import GRLLM

    model = os.environ.get("VLLM_GR_TEST_MODEL", "OpenOneRec/OneRec-1.7B")
    artifact = work_dir / "dynamic-beam.safetensors"
    tokenizer, digest, tokenizer_digest, legal = _build_constraint_artifact(
        model, artifact, beam_width=_WIDTH
    )
    prompts = [_prompt_tokens(tokenizer, 127), _prompt_tokens(tokenizer, 159)[:127]]
    assert prompts[0] != prompts[1], "multi-request regression needs distinct prompts"
    reference: list[list[Any]] = []
    single_reference: list[Any] = []
    # Vary both pruning and widening, then return to a previous schedule so
    # stale histories/KV banks cannot pass as single-request happy-path coverage.
    cases = [(schedule, None) for schedule in _SCHEDULES] + [((32, 16, 8), 3), ((8, 16, 32), 7)]
    for graph, explicit_widths in ((False, True), (True, True), (True, False)):
        with GRLLM(
            **npu_dynamic_engine_args(
                model,
                artifact,
                digest,
                tokenizer_digest,
                beam_width=_WIDTH,
                graph=graph,
                explicit_widths=explicit_widths,
            ),
            compilation_config={"mode": "NONE", "cudagraph_mode": "NONE"},
        ) as llm:
            if graph:
                stats = llm.collective_rpc("get_gr_beam_graph_runtime_stats")[0]
                widths = (8, 16, 32) if explicit_widths else (32,)
                expected_shapes = {(b, w) for b in (1, 2, 4) for w in widths}
                assert expected_shapes == {tuple(shape) for shape in stats["captured_shapes"]}, (
                    stats
                )
                signature = llm.collective_rpc("dynamic_beam_graph_signature")[0]
                assert len({s[2] for s in signature}) == len(expected_shapes)
                assert len({s[3] for s in signature}) == len(expected_shapes)
            active_cases = cases if explicit_widths else cases[:3]
            actual = [
                _run_case(
                    llm,
                    tokenizer,
                    prompts,
                    legal,
                    schedule,
                    returned,
                    graph=graph,
                    full_stages=None
                    if explicit_widths or schedule is None or schedule == (32, 32, 32)
                    else (1,),
                )
                for schedule, returned in active_cases
            ]
            _assert_batch_equal(actual[0], actual[1], "fixed/equal-width compatibility")
            truncated_pairs = (
                ((actual[2], actual[4]), (actual[3], actual[5])) if explicit_widths else ()
            )
            for complete, truncated in truncated_pairs:
                for left, right in zip(complete, truncated, strict=True):
                    assert [list(seq.tokens) for seq in right.sequences] == [
                        list(seq.tokens) for seq in left.sequences[: len(right.sequences)]
                    ]
                    assert [seq.cum_logprob for seq in right.sequences] == pytest.approx(
                        [seq.cum_logprob for seq in left.sequences[: len(right.sequences)]],
                        abs=1e-4,
                        rel=1e-5,
                    )
            if graph:
                for index, (left, right) in enumerate(
                    zip(reference[: len(actual)], actual, strict=True)
                ):
                    _assert_batch_equal(left, right, f"eager/FULL dynamic case {cases[index]}")
            else:
                reference = actual
            # B=1/W=32 has the same token count as captured B=2/W=16. It
            # must replay its own graph and use its own suffix storage.
            single = _run_case(
                llm,
                tokenizer,
                prompts[:1],
                legal,
                None,
                None,
                graph=graph,
            )
            if graph:
                _assert_batch_equal(single_reference, single, "same-token different-B replay")
            else:
                single_reference = single
            if graph:
                assert llm.collective_rpc("dynamic_beam_graph_signature")[0] == signature


@pytest.mark.npu_test
@pytest.mark.slow
@pytest.mark.timeout(960)
def test_npu_dynamic_beam_full_model_eager_graph(tmp_path: Path) -> None:
    env = dict(os.environ)
    env.update(
        USE_TF="0",
        VLLM_ENABLE_V1_MULTIPROCESSING="1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
    )
    command = [sys.executable, "-m", "tests.e2e.test_dynamic_beam_npu", str(tmp_path)]
    with subprocess.Popen(command, cwd=REPO_ROOT, env=env, start_new_session=True) as process:
        try:
            assert process.wait(timeout=900) == 0, "NPU dynamic Beam E2E subprocess failed"
        finally:
            if process.poll() is None:
                if os.name == "posix":
                    getattr(os, "killpg")(process.pid, getattr(signal, "SIGKILL"))
                else:
                    process.kill()
                process.wait()


if __name__ == "__main__":
    _run_regression(Path(sys.argv[1]))
