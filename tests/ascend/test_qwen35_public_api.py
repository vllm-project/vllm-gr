# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Public single-request Qwen3.5 MoE regression on Ascend."""

import json
import math
import os
import random
from pathlib import Path
from typing import cast

import pytest
import torch

from tests.helpers.npu import require_npu


@pytest.mark.l3  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.model_test  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "graph", [pytest.param(False, id="eager"), pytest.param(True, id="graph")]
)
def test_qwen35_moe_beam(graph: bool) -> None:
    model = os.getenv("VLLM_GR_TEST_QWEN35_MODEL")
    video = os.getenv("VLLM_GR_TEST_QWEN35_SID_DIR")
    if not model or not video:
        pytest.skip("Set VLLM_GR_TEST_QWEN35_MODEL and VLLM_GR_TEST_QWEN35_SID_DIR")
    require_npu()

    from vllm.config import CompilationMode, CUDAGraphMode
    from vllm.inputs import tokens_input

    from vllm_gr import GRLLM
    from vllm_gr.platforms.npu.runtime import is_a2_soc
    from vllm_gr.sampling_params import BeamSearchParams

    if is_a2_soc(torch.npu.get_soc_version()):
        pytest.skip("CANN 9.3.0 CausalConv1d does not support Atlas A2")

    catalog = Path(cast(str, video))
    meta = json.loads((catalog / "qwen-sid-map.json").read_text())
    prompt = random.Random(42).choices(range(1000, 100000), k=10239)
    width = 128
    params = BeamSearchParams(
        beam_width=width,
        max_tokens=5,
        temperature=0.0,
        ignore_eos=True,
        begin_token=meta["begin_token"],
        end_token=meta["end_token"],
    )
    gr: dict[str, object] = {
        "beam_only": True,
        "worker_decision": True,
        "beam_width": [width] * 3,
        "candidate_width": [width] * 3,
        "max_decode_steps": 3,
        "beam_batch_sizes": [1],
        "beam_graph_enabled": graph,
        "prefill_graph_enabled": graph,
        "constraint_mode": "table",
        "constraint_table": {
            "path": str(catalog / "qwen-sid-table.safetensors"),
            "format": "constraint_table_v1",
            "backend": "platform",
            "max_top_k": width,
            "digests": {"artifact": meta["artifact_digest"], "tokenizer": meta["tokenizer_digest"]},
        },
    }
    if graph:
        gr["prefill_token_buckets"] = [len(prompt) + 1]
    with GRLLM(
        model=model,
        gr=gr,
        dtype="bfloat16",
        mamba_cache_dtype="bfloat16",
        mamba_ssm_cache_dtype="bfloat16",
        enforce_eager=not graph,
        async_scheduling=True,
        attention_config={"backend": "CUSTOM"},
        tensor_parallel_size=1,
        distributed_executor_backend="uni",
        enable_chunked_prefill=False,
        enable_prefix_caching=False,
        limit_mm_per_prompt={"image": 0, "video": 0},
        block_size=128,
        max_num_seqs=1,
        max_model_len=10248,
        max_num_batched_tokens=10248,
        max_logprobs=width,
        gpu_memory_utilization=0.89,
        kv_cache_memory_bytes=None if graph else 1024**3,
    ) as llm:
        compilation = llm.llm_engine.vllm_config.compilation_config
        assert compilation.mode == CompilationMode.NONE
        assert compilation.cudagraph_mode == CUDAGraphMode.NONE
        (readiness,) = llm.collective_rpc("get_gr_worker_readiness")
        assert readiness["ready"]
        assert {impl["decode_mode"] for impl in readiness["attention_implementations"]} == {"fia"}
        if graph:
            (before,) = llm.collective_rpc("get_gr_beam_graph_runtime_stats")
        compact = llm.beam_search([tokens_input(prompt.copy())], params, output_mode="compact")[0]
        full = llm.beam_search([tokens_input(prompt.copy())], params, output_mode="full")[0]
        rows = [(tuple(s.token_ids), s.cumulative_logprob) for s in compact.sequences]
        assert len(rows) == len({ids for ids, _ in rows}) == width
        assert all(len(ids) == 5 and math.isfinite(score) for ids, score in rows)
        assert rows == [(tuple(s.tokens[len(prompt) :]), s.cum_logprob) for s in full.sequences]
        if graph:
            (after,) = llm.collective_rpc("get_gr_beam_graph_runtime_stats")
            assert after["mode"] == "acl_graph"
            assert after["decode_mode"] == "fia"
            assert after["incremental_gdn"] is True
            assert after["misses"] == after["fallbacks"] == 0
            assert after["next_step"] == -1
            assert after["replays"]["TND"] - before["replays"]["TND"] == 2
            assert after["replays"]["decode"] - before["replays"]["decode"] == 4
            assert after["step_replays"] == [n + 2 for n in before["step_replays"]]
            assert after["prefill_tail"] == 128
            assert after["capture_stats"]["prefill"]["layout_calls"] > 0
            for stage in ("prefill", "decode0", "decode1"):
                calls = after["capture_stats"][stage]
                assert calls["native_conv_calls"] > 0
                assert calls["native_fia_calls"] > 0
