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
from packaging.specifiers import SpecifierSet


def runtime_identity(worker: Any = None) -> dict[str, Any]:
    import importlib
    import json
    import multiprocessing
    import os
    import sys
    from importlib import metadata
    from pathlib import Path

    from vllm.platforms import current_platform

    packages = {}
    for dist_name, module_name in (
        ("vllm", "vllm"),
        ("vllm-gr", "vllm_gr.platforms.npu"),
        ("torch", "torch"),
        ("torch-npu", "torch_npu"),
    ):
        dist = metadata.distribution(dist_name)
        module = importlib.import_module(module_name)
        package_file = f"{module_name.replace('.', '/')}/__init__.py"
        direct_url = json.loads(dist.read_text("direct_url.json") or "{}")
        packages[dist_name] = {
            "version": dist.version,
            "import_file": str(Path(cast(str, module.__file__)).resolve()),
            "distribution_file": str(cast(Path, dist.locate_file(package_file)).resolve()),
            "has_package_file": package_file in (str(f) for f in dist.files or []),
            "editable": direct_url.get("dir_info", {}).get("editable", False),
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
        "packages": packages,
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
        plugin = identity["packages"]["vllm-gr"]
        assert plugin["has_package_file"]
        assert not plugin["editable"]
        assert plugin["import_file"] == plugin["distribution_file"]
        for name, pin in (
            ("vllm", "==0.34.0"),
            ("torch", "==2.10.0"),
            ("torch-npu", "==2.10.0.post7"),
        ):
            assert SpecifierSet(pin).contains(identity["packages"][name]["version"])
    assert worker["packages"] == driver["packages"]
