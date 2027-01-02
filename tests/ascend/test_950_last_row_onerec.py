# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Validate OneRec BSND last-row qualification and replay on one Ascend 950.

Set VLLM_GR_TEST_MODEL to a local OneRec-1.7B checkpoint. Run this module
alone so both engines start in the same fresh, in-process vLLM runtime.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from tests.helpers.onerec_npu import (
    BEGIN_TOKEN,
    END_TOKEN,
    assert_public_outputs,
    build_constraint_artifact,
    prompt_tokens,
)

pytestmark = [pytest.mark.l3, pytest.mark.npu_test, pytest.mark.model_test]

_WIDTH = 128


def _stats(llm: Any, enabled: bool, requests: int) -> dict[str, Any]:
    (stats,) = llm.collective_rpc("get_gr_beam_graph_runtime_stats")
    assert stats["mode"] == "acl_graph"
    assert ("BSND", 1024, 1) in map(tuple, stats["prefill_shapes"])
    assert (1, _WIDTH) in map(tuple, stats["decode_shapes"])
    assert stats.get("bsnd_last_row_ready", False) is enabled
    assert stats.get("bsnd_last_row_qualified", 0) == (2 if enabled else 0)
    assert stats.get("bsnd_last_row_replays", 0) == (requests if enabled else 0)
    return stats


def test_onerec_950_last_row(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = os.environ.get("VLLM_GR_TEST_MODEL", "")
    if not model:
        pytest.skip("Set VLLM_GR_TEST_MODEL to a local OneRec-1.7B checkpoint")
    assert Path(model).is_dir(), model
    monkeypatch.setenv("VLLM_PLUGINS", "vllm_gr,vllm_gr_ascend")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")

    from tests.helpers.npu import require_npu

    require_npu()
    import torch

    from vllm_ascend_native.runtime.soc import ASCEND_950_SOC

    if torch.npu.get_soc_version() != ASCEND_950_SOC:
        pytest.skip("BSND last-row replay requires Ascend 950")
    from vllm_gr import GRLLM
    from vllm_gr.sampling_params import BeamSearchParams
    from vllm_gr.v1.engine.core_client import GRInprocClient

    artifact = tmp_path / "onerec.safetensors"
    tokenizer, digest, tokenizer_digest, legal = build_constraint_artifact(
        model, artifact, beam_width=_WIDTH
    )
    assert len(legal) == _WIDTH * 4 * 4
    # The input processor appends the begin token to each of these histories.
    prompts = [prompt_tokens(tokenizer, 1023), prompt_tokens(tokenizer, 1055)[:1023]]
    assert prompts[0] != prompts[1]
    assert all(len(prompt) == 1023 and len(set(prompt)) > 1 for prompt in prompts)

    def run(enabled: bool) -> list[list[tuple[tuple[int, ...], str, str]]]:
        params = BeamSearchParams(
            beam_width=_WIDTH,
            max_tokens=5,
            temperature=0.0,
            ignore_eos=True,
            include_stop_str_in_output=True,
            begin_token=BEGIN_TOKEN,
            end_token=END_TOKEN,
            length_penalty=1.0,
        )
        results = []
        with GRLLM(
            model=model,
            trust_remote_code=True,
            dtype="bfloat16",
            seed=0,
            attention_config={"backend": "CUSTOM"},
            async_scheduling=True,
            enable_prefix_caching=False,
            enable_chunked_prefill=False,
            distributed_executor_backend="uni",
            max_model_len=20480,
            max_num_batched_tokens=20480,
            max_num_seqs=_WIDTH,
            max_logprobs=_WIDTH,
            gpu_memory_utilization=0.5,
            enforce_eager=False,
            additional_config={"ascend_gr": {"enable_bsnd_last_row": enabled}},
            gr={
                "beam_graph_enabled": True,
                "beam_batch_sizes": [1],
                "decode_graph_batch_size": 1,
                "worker_decision": True,
                "beam_width": [_WIDTH] * 3,
                "candidate_width": [_WIDTH] * 3,
                "max_decode_steps": 3,
                "prefill_graph_enabled": True,
                "prefill_token_buckets": [1024],
                "npu_bsnd_capture_specs": "1024,1",
                "constraint_mode": "table",
                "constraint_table": {
                    "path": str(artifact.resolve()),
                    "format": "constraint_table_v1",
                    "backend": "platform",
                    "max_top_k": _WIDTH,
                    "digests": {"artifact": digest, "tokenizer": tokenizer_digest},
                },
            },
        ) as llm:
            assert isinstance(llm.llm_engine.engine_core, GRInprocClient)
            before = _stats(llm, enabled, 0)
            for index, prompt in enumerate(prompts, start=1):
                outputs = llm.beam_search(
                    [{"prompt_token_ids": prompt.copy()}], params, output_mode="full"
                )
                assert not llm.llm_engine.has_unfinished_requests()
                after = _stats(llm, enabled, index)
                for layout, delta in (("BSND", 1), ("TND", 0), ("decode", 2)):
                    assert after["replays"][layout] - before["replays"][layout] == delta
                assert after["misses"] == before["misses"]
                assert after["fallbacks"] == before["fallbacks"]
                before = after
                assert_public_outputs(tokenizer, [prompt], outputs, legal, 3, beam_width=_WIDTH)
                results.append(
                    [
                        (tuple(seq.tokens), seq.text, float(seq.cum_logprob).hex())
                        for seq in outputs[0].sequences
                    ]
                )
        return results

    reference = run(False)
    candidate = run(True)
    for row, (left, right) in enumerate(zip(reference, candidate, strict=True)):
        for beam, (expected, actual) in enumerate(zip(left, right, strict=True)):
            assert actual == expected, f"request={row}, beam={beam}"
