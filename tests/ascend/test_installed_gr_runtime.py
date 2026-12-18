# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Qualification of the installed plugin through the public offline GR API.

Run from outside the checkout with pytest -o pythonpath=, so the package's
development test configuration cannot shadow the installed wheel with src/.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest


def runtime_identity(worker: Any = None) -> dict[str, Any]:
    import importlib
    import multiprocessing
    import os
    import sys
    from importlib import metadata
    from pathlib import Path

    from vllm.platforms import current_platform

    dist = metadata.distribution("vllm-gr")
    module = importlib.import_module("vllm_gr.platforms.npu")
    package_file = "vllm_gr/platforms/npu/__init__.py"
    plugin = {
        "version": dist.version,
        "import_file": str(Path(cast(str, module.__file__)).resolve()),
        "distribution_file": str(cast(Path, dist.locate_file(package_file)).resolve()),
        "has_package_file": package_file in (str(f) for f in dist.files or []),
    }

    try:
        metadata.distribution("vllm-ascend")
    except metadata.PackageNotFoundError:
        legacy_distribution = False
    else:
        legacy_distribution = True

    def qualified_name(obj: object) -> str:
        cls = type(obj)
        return f"{cls.__module__}.{cls.__qualname__}"

    identity = {
        "pid": os.getpid(),
        "process": multiprocessing.current_process().name,
        "interpreter": sys.executable,
        "plugin": plugin,
        "platform": qualified_name(current_platform),
        "legacy_distribution": legacy_distribution,
        "legacy_modules": sorted(
            name for name in sys.modules if name == "vllm_ascend" or name.startswith("vllm_ascend.")
        ),
        "legacy_libraries": [
            line.split()[-1]
            for line in Path("/proc/self/maps").read_text().splitlines()
            if "vllm_ascend" in line or "vllm-ascend" in line
        ],
    }
    if worker is not None:
        runner = worker.model_runner
        identity.update(
            worker=qualified_name(worker),
            runner=qualified_name(runner),
            device=str(worker.device),
            gr_bound=runner._gr_ready,
            v2_model_runner_env=os.environ.get("VLLM_USE_V2_MODEL_RUNNER"),
        )
    return identity


class RuntimeIdentityExtension:
    """Named, test-only native RPC; no callable or pickle serialization."""

    def get_installed_runtime_identity(self) -> dict[str, Any]:
        return runtime_identity(self)


class UserKVTraceExtension:
    """Observe the native runner's admitted prefix length without changing execution."""

    def start_user_kv_trace(self) -> None:
        worker = cast(Any, self)
        runner = worker.model_runner
        worker._user_kv_trace = []
        worker._user_kv_original = runner.execute_step

        def traced(*args: Any, **kwargs: Any) -> Any:
            admitted = kwargs.get("user_kv_prefill")
            if admitted is not None:
                (hit,) = admitted.user_kv_cached_tokens
                (length,) = admitted.num_prompt_tokens_by_request
                worker._user_kv_trace.append((hit, length))
            return worker._user_kv_original(*args, **kwargs)

        runner.execute_step = traced

    def stop_user_kv_trace(self) -> list[tuple[int, int]]:
        worker = cast(Any, self)
        worker.model_runner.execute_step = worker._user_kv_original
        return cast(list[tuple[int, int]], worker._user_kv_trace)


@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.model_test  # type: ignore[misc]
@pytest.mark.l3  # type: ignore[misc]
def test_installed_onerec_gr_runtime(
    monkeypatch: pytest.MonkeyPatch, record_property: Callable[[str, object], None]
) -> None:
    model = os.environ.get("ONEREC_MODEL")
    if model is None:
        pytest.skip("ONEREC_MODEL must name the local OneRec checkpoint")
    assert Path(cast(str, model)).is_dir()

    # Run this qualification in an isolated, wheel-installed runtime. Native
    # UniProcExecutor runs its worker in the actual EngineCore subprocess.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    monkeypatch.setenv("VLLM_PLUGINS", "vllm_gr,vllm_gr_ascend")
    from vllm_gr.entrypoints.llm import GRLLM
    from vllm_gr.sampling_params import BeamSearchParams

    prompts = [
        {"prompt_token_ids": [1, 2, 3]},
        {"prompt_token_ids": [3, 4]},
    ]
    with GRLLM(
        model=model,
        dtype="bfloat16",
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        data_parallel_size=1,
        distributed_executor_backend="uni",
        worker_extension_cls=f"{__name__}.RuntimeIdentityExtension",
        enforce_eager=True,
        max_model_len=256,
        max_num_batched_tokens=256,
        max_num_seqs=16,
        enable_chunked_prefill=False,
        enable_prefix_caching=True,
        gr={
            "beam_width": [4, 4, 4],
            "candidate_width": [4, 4, 4],
            "max_decode_steps": 3,
            "worker_decision": True,
            "beam_graph_enabled": False,
            "prefill_graph_enabled": False,
            "constraint_mode": "none",
        },
    ) as llm:
        # Exercise both fixed and dynamic requests via the actual Driver,
        # EngineCore scheduler and worker-owned Beam session.
        for widths, parent_widths, retained in (
            (None, None, 4),
            ([2, 4, 3], [2, 3, 2], 3),
        ):
            params = BeamSearchParams(
                beam_width=4,
                max_tokens=3,
                temperature=0.0,
                ignore_eos=True,
                dynamic_beam_widths=widths,
                per_parent_beam_widths=parent_widths,
            )
            outputs = llm.beam_search(prompts, params, output_mode="compact")
            assert len(outputs) == len(prompts)
            for prompt, output in zip(prompts, outputs):
                assert output.prompt_token_ids == tuple(prompt["prompt_token_ids"])
                assert len(output.sequences) == retained
                assert all(len(seq.token_ids) == 3 for seq in output.sequences)
                assert all(math.isfinite(seq.cumulative_logprob) for seq in output.sequences)

        driver = runtime_identity()
        workers = llm.collective_rpc("get_installed_runtime_identity")

    assert len(workers) == 1
    worker = workers[0]
    record_property("driver_runtime", json.dumps(driver, sort_keys=True))
    record_property("engine_core_worker_runtime", json.dumps(worker, sort_keys=True))
    assert worker["pid"] != driver["pid"]
    assert worker["process"] == "EngineCore"
    assert worker["worker"] == "vllm_gr.platforms.npu.worker.AscendWorker"
    assert worker["runner"] == "vllm_gr.platforms.npu.model_runner.AscendModelRunner"
    assert worker["device"].startswith("npu")
    assert worker["gr_bound"]
    assert worker["v2_model_runner_env"] == "1"
    for identity in (driver, worker):
        assert identity["platform"].startswith("vllm_gr.platforms.npu.")
        assert not identity["legacy_distribution"]
        assert not identity["legacy_modules"]
        assert not identity["legacy_libraries"]
        # Verify an installed wheel, not an editable checkout or PYTHONPATH
        # shadow. Both Driver and actual EngineCore/worker must see this file.
        plugin = identity["plugin"]
        assert plugin["has_package_file"]
        assert plugin["import_file"] == plugin["distribution_file"]
    assert worker["plugin"] == driver["plugin"]


@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.model_test  # type: ignore[misc]
@pytest.mark.l3  # type: ignore[misc]
def test_installed_onerec_user_kv_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    model = os.environ.get("ONEREC_MODEL")
    if model is None:
        pytest.skip("ONEREC_MODEL must name the local OneRec checkpoint")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    monkeypatch.setenv("VLLM_PLUGINS", "vllm_gr,vllm_gr_ascend")
    from vllm_gr.entrypoints.llm import GRLLM
    from vllm_gr.sampling_params import BeamSearchParams
    from vllm_gr.user_kv import UserKVRef, history_token_digest

    seed = list(range(1, 257))
    warm = [*seed[:128], *range(1000, 1128)]
    digest = history_token_digest(seed[:128])
    params = BeamSearchParams(beam_width=4, max_tokens=3, temperature=0.0, ignore_eos=True)
    with GRLLM(
        model=model,
        dtype="bfloat16",
        distributed_executor_backend="uni",
        worker_extension_cls=f"{__name__}.UserKVTraceExtension",
        enforce_eager=False,
        max_model_len=512,
        max_num_batched_tokens=512,
        max_num_seqs=4,
        enable_chunked_prefill=False,
        enable_prefix_caching=True,
        block_size=128,
        gpu_memory_utilization=0.5,
        gr={
            "beam_only": True,
            "beam_width": [4, 4, 4],
            "candidate_width": [4, 4, 4],
            "max_decode_steps": 3,
            "worker_decision": True,
            "beam_graph_enabled": True,
            "beam_batch_sizes": [1],
            "npu_decode_execution": "xllm",
            "npu_bsnd_capture_specs": "",
            "prefill_token_buckets": [128, 256],
            "constraint_mode": "none",
            "user_kv": {"enabled": True, "namespace": "native", "max_users": 1, "max_blocks": 8},
        },
    ) as llm:

        def stats() -> Any:
            return llm.collective_rpc("get_gr_beam_graph_runtime_stats")[0]

        def run(tokens: list[int], ref: UserKVRef, expected_cached: int) -> None:
            before = stats()
            llm.collective_rpc("start_user_kv_trace")
            try:
                outputs = llm.beam_search(
                    [{"prompt_token_ids": tokens, "cache_salt": "user-kv-native"}],
                    params,
                    user_kv_refs=[ref],
                    output_mode="compact",
                )
            finally:
                trace = llm.collective_rpc("stop_user_kv_trace")[0]
            assert [tuple(item) for item in trace] == [(expected_cached, len(tokens))]
            assert len(outputs) == 1 and len(outputs[0].sequences) == 4
            assert all(len(seq.token_ids) == 3 for seq in outputs[0].sequences)
            after = stats()
            assert after["replays"]["TND"] - before["replays"]["TND"] == 1
            assert after["replays"]["decode"] - before["replays"]["decode"] == 2
            assert after["misses"] == before["misses"] == 0

        assert (1, 4) in [tuple(shape) for shape in stats()["decode_shapes"]]
        run(seed, UserKVRef("a", "v1", 128, digest, "populate"), 0)
        run(warm, UserKVRef("a", "v1", 128, digest, "reuse"), 128)
        run(warm, UserKVRef("b", "v1", 128, digest, "reuse"), 0)
        assert llm.reset_prefix_cache()
        run(warm, UserKVRef("a", "v1", 128, digest, "reuse"), 0)
