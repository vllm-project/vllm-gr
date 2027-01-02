# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Shared 10K model settings for Qwen3.5 Beam tests on Ascend."""

import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.helpers.npu import require_ascend_950

PROMPT_TOKENS = 10240
MODEL = "VLLM_GR_TEST_QWEN35_MODEL"
SID_DIR = "VLLM_GR_TEST_QWEN35_SID_DIR"


def require_model(*, video: bool = True) -> None:
    if not os.getenv(MODEL) or (video and not os.getenv(SID_DIR)):
        pytest.skip(f"Set {MODEL}" + (f" and {SID_DIR}" if video else ""))
    require_ascend_950()


def video_options(graph: bool) -> tuple[dict[str, Any], dict[str, Any]]:
    catalog = Path(os.environ[SID_DIR])
    width = 128
    meta = json.loads((catalog / "qwen-sid-map.json").read_text())
    table = {
        "path": str(catalog / "qwen-sid-table.safetensors"),
        "format": "constraint_table_v1",
        "backend": "platform",
        "max_top_k": width,
        "digests": {"artifact": meta["artifact_digest"], "tokenizer": meta["tokenizer_digest"]},
    }
    options = model_options([width] * 3, [width] * 3, table, graph=graph)
    options.update(model=os.environ[MODEL], max_logprobs=width)
    return options, dict(
        beam_width=width,
        max_tokens=5,
        temperature=0.0,
        ignore_eos=True,
        begin_token=meta["begin_token"],
        end_token=meta["end_token"],
    )


def video_prompt(seed: int) -> list[int]:
    return random.Random(seed).choices(range(1000, 100000), k=PROMPT_TOKENS - 1)


def ranked_rows(result: Any, width: int) -> list[tuple[tuple[int, ...], float]]:
    rows = [(tuple(s.token_ids), s.cumulative_logprob) for s in result.sequences]
    assert len(rows) == len({ids for ids, _ in rows}) == width
    assert all(len(ids) == 5 and math.isfinite(score) for ids, score in rows)
    return rows


def model_options(
    widths: list[int], candidates: list[int], table: dict[str, Any], *, graph: bool
) -> dict[str, Any]:
    gr: dict[str, Any] = {
        "beam_only": True,
        "worker_decision": True,
        "beam_width": widths,
        "candidate_width": candidates,
        "max_decode_steps": 3,
        "beam_batch_sizes": [1],
        "prefix_policy": "off",
        "beam_graph_enabled": graph,
        "prefill_graph_enabled": graph,
        "constraint_mode": "table",
        "constraint_table": table,
    }
    if graph:
        gr["prefill_token_buckets"] = [PROMPT_TOKENS]
    return dict(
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
        language_model_only=True,
        block_size=128,
        max_num_seqs=1,
        max_model_len=PROMPT_TOKENS + 8,
        max_num_batched_tokens=PROMPT_TOKENS + 8,
    )


def run_isolated(file: str, *args: str) -> None:
    # Keep the uni worker in the subprocess so it sees the test-only overrides.
    subprocess.run(
        [sys.executable, "-m", f"tests.ascend.{Path(file).stem}", *args],
        cwd=Path(__file__).resolve().parents[2],
        env={**os.environ, "VLLM_ENABLE_V1_MULTIPROCESSING": "0"},
        check=True,
    )


def check_dispatch(before: dict[str, Any], after: dict[str, Any], *, graph: bool) -> None:
    if graph:
        assert after["mode"] == "acl_graph" and after["any_graph_captured"]
        assert after["next_step"] == -1
        assert after["replays"]["decode"] - before["replays"]["decode"] == 2
        assert after["incremental_gdn"]
        assert after["misses"] == after["fallbacks"] == 0
        assert after["replays"]["TND"] - before["replays"]["TND"] == 1
        assert after["step_replays"] == [count + 1 for count in before["step_replays"]]
        assert len(after["step_replays"]) == 2
        for stage in ("decode0", "decode1"):
            calls = after["capture_stats"][stage]
            native = calls["native_conv_calls"]
            assert native > 0
            assert calls["delta_calls"] == native
            assert calls["conv_scratch_calls"] == (native if stage == "decode1" else 0)
        return

    assert after["mode"] == "eager" and not after["any_graph_captured"]
    start, end = before["eager_gdn_stats"], after["eager_gdn_stats"]
    layers = end["gdn_layers"]
    assert layers == start["gdn_layers"] > 0
    assert end["native_conv_calls"] - start["native_conv_calls"] == 3 * layers
    assert end["delta_calls"] - start["delta_calls"] == 2 * layers
