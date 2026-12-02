# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Qualification of the installed plugin through the public offline GR API.

Run from outside the checkout with pytest -o pythonpath=, so the package's
development test configuration cannot shadow the installed wheel with src/.
"""

import json
import math
import os
from pathlib import Path

import pytest
from packaging.specifiers import SpecifierSet


@pytest.mark.npu_test
@pytest.mark.model_test
@pytest.mark.l3
def test_installed_onerec_gr_runtime(monkeypatch, record_property):
    model = os.environ.get("ONEREC_MODEL")
    if model is None:
        pytest.skip("ONEREC_MODEL must name the local OneRec checkpoint")
    assert Path(model).is_dir()

    # Run this qualification in an isolated, wheel-installed runtime. Native
    # UniProcExecutor runs its worker in the actual EngineCore subprocess.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    monkeypatch.setenv("VLLM_PLUGINS", "vllm_gr,vllm_gr_ascend")
    from vllm_gr.entrypoints.llm import GRLLM
    from vllm_gr.sampling_params import BeamSearchParams

    def runtime_identity(worker_wrapper=None):
        # Keep the callback self-contained so native collective_rpc can
        # serialize it to EngineCore without installing a test-only plugin.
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
            ("vllm-gr", "vllm_gr"),
            ("vllm-gr-ascend", "vllm_gr_ascend"),
            ("torch", "torch"),
            ("torch-npu", "torch_npu"),
        ):
            dist = metadata.distribution(dist_name)
            module = importlib.import_module(module_name)
            package_file = f"{module_name}/__init__.py"
            direct_url = json.loads(dist.read_text("direct_url.json") or "{}")
            packages[dist_name] = {
                "version": dist.version,
                "import_file": str(Path(module.__file__).resolve()),
                "distribution_file": str(dist.locate_file(package_file).resolve()),
                "has_package_file": package_file in (str(f) for f in dist.files or []),
                "editable": direct_url.get("dir_info", {}).get("editable", False),
            }

        try:
            metadata.distribution("vllm-ascend")
        except metadata.PackageNotFoundError:
            legacy_distribution = False
        else:
            legacy_distribution = True

        def qualified_name(obj):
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
                name
                for name in sys.modules
                if name == "vllm_ascend" or name.startswith("vllm_ascend.")
            ),
            "legacy_libraries": [
                line.split()[-1]
                for line in Path("/proc/self/maps").read_text().splitlines()
                if "vllm_ascend" in line or "vllm-ascend" in line
            ],
        }
        if worker_wrapper is not None:
            worker = worker_wrapper.worker
            runner = worker.model_runner
            identity.update(
                worker=qualified_name(worker),
                runner=qualified_name(runner),
                device=str(worker.device),
                gr_bound=runner._gr_ready,
            )
        return identity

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
        enforce_eager=True,
        max_model_len=256,
        max_num_batched_tokens=256,
        max_num_seqs=16,
        enable_chunked_prefill=False,
        enable_prefix_caching=True,
        gr={
            "beam_max_width": 4,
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
        workers = llm.collective_rpc(runtime_identity)

    assert len(workers) == 1
    worker = workers[0]
    record_property("driver_runtime", json.dumps(driver, sort_keys=True))
    record_property("engine_core_worker_runtime", json.dumps(worker, sort_keys=True))
    assert worker["pid"] != driver["pid"]
    assert worker["process"] == "EngineCore"
    assert worker["worker"] == "vllm_gr_ascend.worker.AscendWorker"
    assert worker["runner"] == "vllm_gr_ascend.model_runner.AscendModelRunner"
    assert worker["device"].startswith("npu")
    assert worker["gr_bound"]
    for identity in (driver, worker):
        assert identity["platform"].startswith("vllm_gr_ascend.")
        assert not identity["legacy_distribution"]
        assert not identity["legacy_modules"]
        assert not identity["legacy_libraries"]
        # Verify an installed wheel, not an editable checkout or PYTHONPATH
        # shadow. Both Driver and actual EngineCore/worker must see this file.
        plugin = identity["packages"]["vllm-gr-ascend"]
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
