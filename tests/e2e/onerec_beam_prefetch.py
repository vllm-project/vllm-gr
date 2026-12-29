# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check the handoff from eager OneRec Prefill to Beam Decode graph replay."""

import os
import sys
from unittest.mock import patch

import torch
from vllm.inputs import tokens_input
from vllm.model_executor.offloader import PrefetchOffloader, get_offloader

from vllm_gr.entrypoints.gr import GRLLM
from vllm_gr.outputs import CompactBeamSearchSequence
from vllm_gr.sampling_params import BeamSearchParams
from vllm_gr.v1.worker.cuda.beam_decode_graph import BeamDecodeGraph
from vllm_gr.v1.worker.cuda.v2 import gpu_beam_stage_runner_v2 as stage


def check_prefetch(timing: str) -> None:
    assert timing in ("normal", "delayed")
    params = BeamSearchParams(beam_width=5, max_tokens=3, temperature=1.0, ignore_eos=True)
    with GRLLM(
        model=os.environ.get("VLLM_GR_TEST_MODEL", "OpenOneRec/OneRec-1.7B"),
        dtype="bfloat16",
        seed=17,
        attention_config={"backend": "CUSTOM"},
        compilation_config={"mode": 0, "cudagraph_mode": "NONE"},
        async_scheduling=True,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        max_num_seqs=4,
        max_model_len=2048,
        max_num_batched_tokens=4096,
        kv_cache_memory_bytes=1024**3,
        max_logprobs=5,
        offload_group_size=1,
        offload_num_in_group=1,
        offload_prefetch_step=1,
        gr={
            "beam_width": [5],
            "candidate_width": [5],
            "beam_batch_sizes": [1],
            "max_decode_steps": 3,
            "constraint_mode": "none",
            "prefix_policy": "off",
            "prefill_graph_enabled": False,
            "beam_graph_enabled": True,
            "worker_decision": True,
            "dense_prefill": "off",
        },
    ) as llm:
        loader = get_offloader()
        assert isinstance(loader, PrefetchOffloader)
        num_layers = llm.llm_engine.model_config.get_total_num_hidden_layers()
        assert len(loader.module_offloaders) == num_layers

        def run() -> tuple[CompactBeamSearchSequence, ...]:
            prompt = tokens_input(list(range(1000, 1128)))
            (output,) = llm.beam_search([prompt], params, output_mode="compact")
            return tuple(output.sequences)

        prefetch = loader._start_prefetch
        replay = BeamDecodeGraph.replay
        events: list[tuple[str, int]] = []
        replay_waits: list[int] = []

        def start_prefetch(layer_idx: int) -> None:
            if layer_idx == 0:
                # The last Prefill layer reuses the shared slot for the first Decode layer.
                events.append(("prefetch", layer_idx))
                if timing == "delayed":
                    with torch.cuda.stream(loader.copy_stream):
                        torch.cuda._sleep(60_000_000)
            prefetch(layer_idx)

        def observe_replay(graph: BeamDecodeGraph) -> torch.Tensor:
            before = wait.call_count
            result = replay(graph)
            replay_waits.append(wait.call_count - before)
            events.append(("replay", graph.signature.num_model_rows))
            return result

        with (
            patch.object(loader, "sync_prev_onload", wraps=loader.sync_prev_onload) as wait,
            patch.object(BeamDecodeGraph, "replay", observe_replay),
        ):
            # Share weights and buffers. Only the reference bypasses graph replay.
            with patch.object(stage, "should_replay_decode_graph_v2", return_value=False) as gate:
                reference = run()
            assert gate.call_count == 2 and not events, "Expected two eager V2 Decode steps"
            assert len(reference) == 5 and all(len(s.token_ids) == 3 for s in reference)

            with patch.object(loader, "_start_prefetch", start_prefetch):
                actual = run()

        assert events == [("prefetch", 0), ("replay", 5), ("replay", 5)], events
        # Ordered compact sequences include token IDs, score and both stop fields.
        assert actual == reference, (timing, reference, actual)
        # A fast copy can mask a missing wait in the output comparison.
        assert replay_waits == [1, 1], replay_waits


if __name__ == "__main__":
    check_prefetch(sys.argv[1])
