# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compare Qwen3.5 Beam search on a saved user history with a full Prefill."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Literal

import pytest

from tests.e2e.test_qwen35_hybrid_prefill_gpu import _engine_args

pytestmark = [pytest.mark.gpu_test, pytest.mark.model_test, pytest.mark.slow, pytest.mark.l3]

_Operation = Literal["populate", "reuse"]
_WIDTH = 20
_GRID = 64
# Histories shorter than, equal to, and longer than one 576-token native block.
_HISTORIES = (64, 500, 576, 1024, 1152, 3000)
# One token takes a full Prefill. The longest suffix crosses a block boundary.
_SUFFIXES = (1, 2, 64, 700)


def _cases() -> list[tuple[str, int, list[int], _Operation, int]]:
    """Return (uid, history length, prompt, operation, expected cached tokens)."""
    import random

    rng = random.Random(0)
    cases: list[tuple[str, int, list[int], _Operation, int]] = []
    for length in _HISTORIES:
        history = [rng.randrange(1000, 100000) for _ in range(length)]
        saved = length // _GRID * _GRID
        for i, suffix in enumerate((33, *_SUFFIXES, 64)):
            prompt = history + [rng.randrange(1000, 100000) for _ in range(suffix)]
            hit = saved if i and len(prompt) - saved >= 2 else 0
            cases.append((f"user-{length}", length, prompt, "reuse" if i else "populate", hit))
            if i == 0 and length == 576:
                # A prompt ending on the saved boundary can export only 512.
                # It still runs full Prefill and the next hit must retain 576.
                cases.append((f"user-{length}", length, history, "populate", 0))
    # Come back to earlier users after other requests used the block pool.
    cases.extend(case for case in cases[:12] if case[3] == "reuse")
    return cases


def _run(model_env: str, mode: str, path: Path) -> None:
    from vllm_gr.entrypoints.gr import GRLLM
    from vllm_gr.sampling_params import BeamSearchParams
    from vllm_gr.user_kv import UserKVRef, history_token_digest

    managed = mode == "user_kv"
    args = _engine_args(model_env)
    args.update(kv_cache_memory_bytes=3 * 1024**3, enable_prefix_caching=managed)
    gr: dict[str, Any] = dict(
        beam_width=[_WIDTH],
        candidate_width=[_WIDTH],
        beam_batch_sizes=[1],
        max_decode_steps=3,
        constraint_mode="none",
        prefix_policy="off",
        prefill_graph_enabled=False,
        beam_graph_enabled=False,
        worker_decision=True,
        dense_prefill="off",
    )
    if managed:
        # FlashInfer (H100) otherwise saves states only at native block boundaries.
        args["prefix_match_unit"] = _GRID
        gr["user_kv"] = dict(enabled=True, namespace="test", max_users=8, max_blocks=64)
    params = BeamSearchParams(beam_width=_WIDTH, max_tokens=3, ignore_eos=True, temperature=1.0)
    results = []
    with GRLLM(**args, attention_config={"backend": "CUSTOM"}, gr=gr) as llm:
        dispatched: list[tuple[int, int]] = []
        populated: set[str] = set()
        if managed:
            cache = llm.llm_engine.engine_core.engine_core.scheduler._gr_user_kv_cache
            assert cache.layout.alignment == _GRID
            record_hit = cache.record_hit

            def record(state: Any) -> None:
                # Observe only the accepted Prefill after the native export check.
                record_hit(state)
                dispatched.append((state.computed_tokens, len(state.checkpoints)))

            cache.record_hit = record
        for uid, length, prompt, operation, expected in _cases():
            options: dict[str, Any] = {}
            if managed:
                digest = history_token_digest(prompt[:length])
                options["user_kv_refs"] = [UserKVRef(uid, "v1", length, digest, operation)]
            (result,) = llm.beam_search(
                [{"prompt_token_ids": prompt}],
                params,
                output_mode="full",
                use_tqdm=False,
                **options,
            )
            if managed:
                export = operation == "populate" and uid not in populated
                groups = len(cache.layout.state_group_ids) if export else 0
                assert dispatched == [(expected, groups)], (uid, len(prompt), operation, dispatched)
                dispatched.clear()
                if operation == "populate":
                    populated.add(uid)
            assert len(result.sequences) == _WIDTH
            results.append([[s.tokens[len(prompt) :], s.cum_logprob] for s in result.sequences])
    path.write_text(json.dumps(results))


@pytest.mark.timeout(900)  # type: ignore[misc]
def test_qwen35_hybrid_user_kv(tmp_path: Path) -> None:
    model_env = "VLLM_GR_QWEN35_MODEL"
    if not os.environ.get(model_env):
        pytest.skip(f"Set {model_env} to the local Qwen3.5 checkpoint")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("Qwen3.5 hybrid Beam requires CUDA")
    results = {}
    for mode in ("full", "user_kv"):
        path = tmp_path / f"{mode}.json"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "tests.e2e.test_qwen35_hybrid_user_kv_gpu",
                model_env,
                mode,
                str(path),
            ],
            env={
                **os.environ,
                "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
                "VLLM_BATCH_INVARIANT": "1",
            },
            check=True,
            timeout=420,
        )
        results[mode] = json.loads(path.read_text())
    cases = _cases()
    assert len(results["full"]) == len(results["user_kv"]) == len(cases)
    # Ordered item IDs and scores must be equal, not close.
    different = [
        (uid, len(prompt), operation)
        for (uid, _, prompt, operation, _), full, reused in zip(
            cases, results["full"], results["user_kv"], strict=True
        )
        if full != reused
    ]
    assert not different


if __name__ == "__main__":
    _run(sys.argv[1], sys.argv[2], Path(sys.argv[3]))
