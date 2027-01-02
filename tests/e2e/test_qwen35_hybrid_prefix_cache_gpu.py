# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compare Qwen3.5 Beam search on a native prefix cache hit with a full Prefill."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from tests.e2e.test_qwen35_hybrid_prefill_gpu import _engine_args
from tests.e2e.test_qwen35_hybrid_user_kv_gpu import (
    _BUCKETS,
    _WIDTH,
    _check_capture_slots,
    _check_graph_request,
)
from tests.helpers.beam_decode_replay import record_decode_graphs

pytestmark = [pytest.mark.gpu_test, pytest.mark.model_test, pytest.mark.slow, pytest.mark.l3]

# Without prefix_match_unit, FlashInfer (H100) saves states at native block boundaries.
_BLOCK = 576
_Case = tuple[str, tuple[list[int], ...], int, int]


def _cases(block: int = _BLOCK) -> list[_Case]:
    """Return (name, prompts, reused tokens, saved prompt position)."""
    import random

    rng = random.Random(0)

    def new(length: int) -> list[int]:
        return [rng.randrange(1000, 100000) for _ in range(length)]

    a, b = new(2 * block + 100), new(5 * block + 120)
    grown = [*a, *new(block)]
    return [
        ("short", (new(128),), 0, 0),
        # One token after the boundary would run GDN as Decode, so nothing is saved.
        ("one-token-suffix", (new(block + 1),), 0, 0),
        ("miss", (a,), 0, 2 * block),
        ("hit", (a,), 2 * block, 0),
        ("hit-new-suffix", ([*a[: 2 * block + 7], *new(300)],), 2 * block, 0),
        ("hit-two-tokens", (a[: 2 * block + 2],), 2 * block, 0),
        # Attention pages match, but no state was saved this early.
        ("shorter", (a[: block + 50],), 0, block),
        ("shorter-hit", (a[: block + 50],), block, 0),
        ("hit-and-save", (grown,), 2 * block, 3 * block),
        ("hit-saved-after-hit", ([*grown, 5, 6],), 3 * block, 0),
        ("aligned", (new(2 * block),), 0, block),
        ("long-miss", (b,), 0, 5 * block),
        # A batch with several prompts ignores the cache and leaves it intact.
        ("two-prompts", (a, b), 0, 0),
        ("long-hit", (b,), 5 * block, 0),
        ("hit-again", (a,), 2 * block, 0),
    ]


def _shared_items(expected: Any, got: Any) -> float:
    """Return the share of generated items that two single-prompt results have in common."""
    left, right = ({tuple(tokens) for tokens, _ in rows[0]} for rows in (expected, got))
    return len(left & right) / len(left)


@contextmanager
def _record_prefill_modes(llm: Any) -> Iterator[list[Any]]:
    worker = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker
    manager = worker.model_runner.cudagraph_manager
    dispatch = manager.dispatch
    modes: list[Any] = []

    def observe(*args: Any, **kwargs: Any) -> Any:
        result = dispatch(*args, **kwargs)
        modes.append(result.cg_mode.name)
        return result

    with patch.object(manager, "dispatch", observe):
        yield modes


def _run(model_env: str, mode: str, path: Path) -> None:
    from vllm_gr.entrypoints.gr import GRLLM
    from vllm_gr.sampling_params import BeamSearchParams

    cached = not mode.startswith("full")
    graphs = mode.startswith("graph") or mode == "full_default_kernels"
    args = _engine_args(model_env)
    args.update(
        kv_cache_memory_bytes=3 * 1024**3,
        enable_prefix_caching=cached,
        max_num_batched_tokens=8192,
    )
    gr: dict[str, Any] = {
        "beam_width": [_WIDTH],
        "candidate_width": [_WIDTH],
        "beam_batch_sizes": [1, 2],
        "max_decode_steps": 3,
        "constraint_mode": "none",
        "prefix_policy": "off",
        "prefill_graph_enabled": graphs,
        "beam_graph_enabled": graphs,
        "worker_decision": True,
        "dense_prefill": "off",
    }
    if graphs:
        buckets = list(_BUCKETS)
        if mode.endswith("default_kernels"):
            # FULL replays only exact sizes on H100. Offer one to a Prefill that saves states.
            buckets = sorted({*buckets, len(_cases()[2][1][0])})
        gr.update(prefill_token_buckets=buckets, decode_graph_widths=[5])
        args.update(
            enforce_eager=False,
            compilation_config={"mode": 0, "cudagraph_mode": "FULL_AND_PIECEWISE"},
        )
    searches = [
        BeamSearchParams(beam_width=_WIDTH, max_tokens=3, ignore_eos=True, temperature=1.0),
        BeamSearchParams(
            beam_width=_WIDTH,
            max_tokens=3,
            ignore_eos=True,
            temperature=1.0,
            dynamic_beam_widths=[5, _WIDTH, 8],
            per_parent_beam_widths=[5, 4, 2],
        ),
        BeamSearchParams(beam_width=_WIDTH, max_tokens=1, ignore_eos=True, temperature=1.0),
    ]
    rows = []
    with (
        record_decode_graphs() as decode_graphs,
        _check_capture_slots() if mode == "graph" else nullcontext(),
        GRLLM(**args, attention_config={"backend": "CUSTOM"}, gr=gr) as llm,
    ):
        prefills: list[tuple[int, int]] = []
        if cached:
            scheduler = llm.llm_engine.engine_core.engine_core.scheduler
            cache = scheduler._gr_hybrid_prefix_cache
            assert cache.block_size == _BLOCK
            commit = cache.commit_prefill

            def record(state: Any, plan: Any) -> None:
                commit(state, plan)
                prefills.append((state.computed_tokens, state.saved_tokens))

            cache.commit_prefill = record
        for name, prompts, reused, saved in _cases():
            outputs = []
            for index, params in enumerate(searches):
                # The first search saves the states. Later ones run on top of them.
                repeat = index > 0 and saved > 0
                hit, save = (saved, 0) if repeat else (reused, saved)
                single = len(prompts) == 1
                widths = tuple(params.dynamic_beam_widths or [_WIDTH] * params.max_tokens)
                query = len(prompts[0]) - hit
                check: Any = nullcontext([])
                if mode == "graph" and single and params.max_tokens > 1:
                    check = _check_graph_request(llm, query, widths, decode_graphs)
                elif mode == "graph_default_kernels" and single:
                    check = _record_prefill_modes(llm)
                with check as modes:
                    results = llm.beam_search(
                        [{"prompt_token_ids": ids} for ids in prompts],
                        params,
                        output_mode="full",
                        use_tqdm=False,
                    )
                if cached:
                    assert prefills == ([(hit, save)] if single else []), (name, index, prefills)
                    prefills.clear()
                if modes:
                    # FULL capture does not record the export of GDN states.
                    full = name == "short"
                    expected = "FULL" if full else "PIECEWISE" if query <= _BUCKETS[-1] else "NONE"
                    assert modes == [expected], (name, index, modes)
                outputs.append(
                    [
                        [[s.tokens[len(ids) :], s.cum_logprob] for s in result.sequences]
                        for ids, result in zip(prompts, results, strict=True)
                    ]
                )
            rows.append([name, outputs])
        if cached:
            assert llm.llm_engine.reset_prefix_cache()
            llm.beam_search([{"prompt_token_ids": _cases()[2][1][0]}], searches[0], use_tqdm=False)
            assert prefills == [(0, 2 * _BLOCK)]
    path.write_text(json.dumps(rows))


@pytest.mark.timeout(1320)  # type: ignore[misc]
def test_qwen35_hybrid_prefix_cache(tmp_path: Path) -> None:
    model_env = "VLLM_GR_QWEN35_MODEL"
    if not os.environ.get(model_env):
        pytest.skip(f"Set {model_env} to the local Qwen3.5 checkpoint")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("Qwen3.5 hybrid Beam requires CUDA")
    rows = {}
    for mode in ("full", "eager", "graph", "full_default_kernels", "graph_default_kernels"):
        path = tmp_path / f"{mode}.json"
        subprocess.run(
            [sys.executable, "-m", __name__, model_env, mode, str(path)],
            env={
                **os.environ,
                "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
                # Bitwise comparison needs it. Prefix caching itself does not.
                "VLLM_BATCH_INVARIANT": "0" if mode.endswith("default_kernels") else "1",
                "VLLM_USE_BREAKABLE_CUDAGRAPH": "1",
            },
            check=True,
            timeout=420,
        )
        rows[mode] = json.loads(path.read_text())
    reference = rows["full"]
    for mode in ("eager", "graph"):
        different = [
            (mode, name)
            for (name, got), (_, expected) in zip(rows[mode], reference, strict=True)
            if got != expected
        ]
        assert not different, different
    # Default kernels round differently for other lengths and graph modes. Prefills that
    # neither read nor save run the same kernels as without the cache, FULL included.
    same = 0
    pairs = zip(_cases(), rows["full_default_kernels"], rows["graph_default_kernels"], strict=True)
    for (name, _, reused, saved), (_, expected), (_, got) in pairs:
        if not reused and not saved:
            assert got == expected, name
            same += 1
        else:
            # A wrong state changes most items. Rounding changes few of them.
            shared = [_shared_items(x, y) for x, y in zip(expected, got, strict=True)]
            print("SHARED", name, [round(value, 2) for value in shared])
            assert min(shared) >= 0.6, (name, shared)
    assert same == 3


if __name__ == "__main__":
    _run(sys.argv[1], sys.argv[2], Path(sys.argv[3]))
