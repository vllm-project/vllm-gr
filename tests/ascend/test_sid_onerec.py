# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""A real Beam workload for the optional SID Decode path, with the stock path as oracle."""

from __future__ import annotations

import hashlib
import itertools
import os
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

pytestmark = [pytest.mark.l3, pytest.mark.npu_test, pytest.mark.model_test]


@pytest.mark.parametrize(  # type: ignore[misc]
    "depth,width,dtype",
    [
        (3, 128, "bfloat16"),
        (4, 128, "bfloat16"),
        (3, 32, "bfloat16"),
        (4, 32, "bfloat16"),
        (3, 64, "float16"),
        (4, 96, "float16"),
        (3, 16, "bfloat16"),
    ],
)
def test_sid_decode_matches_stock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, depth: int, width: int, dtype: str
) -> None:
    model = os.getenv("ONEREC_MODEL")
    if not model or not Path(model).is_dir():
        pytest.skip("Set ONEREC_MODEL to the local OneRec-1.7B checkpoint")
    monkeypatch.setenv("VLLM_PLUGINS", "vllm_gr,vllm_gr_ascend")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    pytest.importorskip("torch_npu")
    import torch

    from vllm_ascend_native.runtime.soc import is_a2_soc

    if not torch.npu.is_available() or not is_a2_soc(torch.npu.get_soc_version()):
        pytest.skip("Requires an Ascend A2 device")
    # Repeated graph captures in one Python process retain device memory
    # across configurations. Keep both arms together, but isolate each pair.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy, sys; from pathlib import Path; "
            "runpy.run_path(sys.argv[1])['_check_sid_pair']("
            "Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])",
            __file__,
            str(tmp_path),
            str(depth),
            str(width),
            dtype,
        ],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        check=True,
        timeout=1200,
    )


def _check_sid_pair(tmp_path: Path, depth: int, width: int, dtype: str) -> None:
    from transformers import AutoConfig, AutoTokenizer
    from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode

    from vllm_gr import GRLLM
    from vllm_gr.constraints.artifact import build_trie_artifact
    from vllm_gr.constraints.tokenizer_digest import compute_tokenizer_digest
    from vllm_gr.platforms.npu.gr.beam import narrow_trie
    from vllm_gr.sampling_params import BeamSearchParams

    model = os.environ["ONEREC_MODEL"]
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    ids = tok.get_vocab()
    digest = compute_tokenizer_digest(tok)
    rows: list[tuple[int, ...]] = [
        (ids[f"<s_a_{a}>"], ids[f"<s_b_{b}>"], ids[f"<s_c_{c}>"])
        for a, b, c in itertools.product(range(width), range(4), range(4))
    ]
    if depth == 4:
        rows = [row + (ids[f"<s_a_{t}>"],) for row in rows for t in (0, 1)]
    data = build_trie_artifact(
        [rows],
        vocab_size=AutoConfig.from_pretrained(model, local_files_only=True).vocab_size,
        tokenizer_digest=digest,
    )
    path = tmp_path / "catalog.safetensors"
    path.write_bytes(data)
    ref: dict[tuple[int, int], list[list[tuple[tuple[int, ...], float]]]] = {}
    for fast in (False, True):
        with GRLLM(
            model=model,
            dtype=dtype,
            enforce_eager=False,
            seed=0,
            compilation_config=CompilationConfig(
                mode=CompilationMode.VLLM_COMPILE,
                cudagraph_mode=CUDAGraphMode.NONE,
                compile_sizes=sorted({32, 128, width, width * 4}),
            ),
            enable_prefix_caching=False,
            max_model_len=512,
            max_num_batched_tokens=1024,
            max_num_seqs=4,
            gpu_memory_utilization=0.5,
            block_size=128,
            enable_chunked_prefill=False,
            gr=dict(
                beam_width=[width] * depth,
                candidate_width=[width] * depth,
                beam_batch_sizes=[1, 4],
                max_decode_steps=depth,
                worker_decision=True,
                constraint_mode="table",
                npu_stage_lm_head=True,
                npu_bsnd_capture_specs="32,1;128,4",
                beam_graph_enabled=True,
                prefill_graph_enabled=True,
                prefill_token_buckets=[32, 128],
                decode_graph_batch_size=4,
                constraint_table=dict(
                    backend="platform",
                    format="constraint_trie_v1",
                    path=str(path),
                    max_top_k=width,
                    digests=dict(
                        artifact="sha256:" + hashlib.sha256(data).hexdigest(), tokenizer=digest
                    ),
                ),
            ),
            additional_config={
                "ascend_gr": {"enable_trie_projection": True, "enable_sid_fastpaths": fast}
            },
        ) as llm:
            params = BeamSearchParams(
                beam_width=width, max_tokens=depth, temperature=0.7, ignore_eos=True
            )

            def stats() -> dict[str, Any]:
                status = llm.collective_rpc("get_gr_beam_graph_runtime_stats")[0]
                assert isinstance(status, dict)
                return status

            for batch, seed in ((1, 1), (4, 2), (4, 3), (1, 1)):
                inputs = [
                    {"prompt_token_ids": [123] * 30 + [72 + seed + i, ids["<|sid_begin|>"]]}
                    for i in range(batch)
                ]
                before = stats()
                # Observe only this request, excluding startup and readiness probes.
                with patch.object(
                    narrow_trie, "select_narrow_trie", wraps=narrow_trie.select_narrow_trie
                ) as select:
                    resp = llm.beam_search(inputs, params, output_mode="compact")
                steps = {call.args[1].current_step for call in select.call_args_list}
                assert steps == (set(range(depth)) if fast else set())
                after = stats()
                assert after["full_dispatches"] - before["full_dispatches"] == depth - 1
                assert after["fallbacks"] == before["fallbacks"]
                assert after["replays"]["BSND"] - before["replays"]["BSND"] == 1
                output = [
                    [(tuple(s.token_ids), s.cumulative_logprob) for s in o.sequences] for o in resp
                ]
                assert len(output) == batch and all(len(seq) == width for seq in output)
                if fast:
                    assert output == ref[batch, seed]
                    live = after["sid_decode"][f"{batch}:{width}"]
                    expected = list(range(1, depth - 1)) if width % 32 == 0 else []
                    assert live["shorter"] == expected
                    assert "qkv" in live["operators"]
                    if os.getenv("VLLM_GR_TEST_XATTENTION_OUT_REQUIRED") == "1":
                        assert "xattention_out" in live["operators"]
                else:
                    assert "sid_decode" not in after
                    assert ref.setdefault((batch, seed), output) == output
