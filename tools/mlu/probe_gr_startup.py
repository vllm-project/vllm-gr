# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Verify installed P1 discovery, native execution, and GR startup rejection.

This probe uses the single-rank UniProcExecutor. Its synchronous Worker RPC
runs on the live EngineCore's Python stack and inspects that Core in place.
An executor that dispatches the RPC to another thread or process is unsupported.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import sys
from contextlib import suppress
from importlib import metadata
from inspect import unwrap
from pathlib import Path
from types import FrameType
from unittest.mock import patch

_NATIVE_WORKER = "vllm_mlu.v1.worker.gpu_worker.MLUWorker"
_NATIVE_RUNNER = "vllm_mlu.v1.worker.gpu.model_runner.MLUModelRunner"
_NATIVE_PLATFORM = "vllm_mlu.platforms.mlu.MLUPlatform"
_GR_WORKER = "vllm_gr.v1.worker.mlu.worker.MLUGRWorker"
_GR_RUNNER = "vllm_gr.v1.worker.mlu.model_runner.MLUGRModelRunner"
_GR_PLATFORM = "vllm_gr.platforms.mlu.platform.MLUGRPlatform"
_GR_REJECTION = "MLU GR requires an enabled single-Trie platform table with max_top_k=4"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def installed_origin(module, distribution: str) -> str:
    origin = Path(module.__file__).resolve()
    dist = metadata.distribution(distribution)
    recorded_path = Path(*module.__name__.split("."))
    if origin.name == "__init__.py":
        recorded_path /= "__init__.py"
    else:
        recorded_path = recorded_path.with_suffix(".py")
    require(recorded_path in (dist.files or ()), f"Missing {recorded_path} in the wheel RECORD")
    expected = Path(dist.locate_file(recorded_path)).resolve()
    require(dist.read_text("WHEEL") is not None, f"Missing wheel metadata for {distribution}")
    require(origin == expected, f"{distribution} imported from {origin}, expected {expected}")
    return str(origin)


def check_installed_origins() -> dict[str, str]:
    import vllm_gr

    # Reject a checkout import before loading its platform or vendor runtime.
    package = installed_origin(vllm_gr, "vllm-gr")
    from vllm_gr.platforms.mlu import platform as gr_mlu_platform

    return {
        "vllm-gr": package,
        "mlu_platform": installed_origin(gr_mlu_platform, "vllm-gr"),
    }


def engine_options(model: Path) -> dict:
    return {
        "model": str(model),
        "tokenizer": str(model),
        "dtype": "bfloat16",
        "enforce_eager": True,
        "enable_chunked_prefill": False,
        "async_scheduling": True,
        "tensor_parallel_size": 1,
        "max_model_len": 256,
        "max_num_seqs": 1,
        "kv_cache_memory_bytes": 256 * 1024**2,
        "disable_log_stats": True,
        "seed": 0,
    }


def verify_config_rejection(model: Path, profiles: tuple[tuple[str, str], ...]) -> dict[str, str]:
    from vllm.engine.arg_utils import EngineArgs

    from vllm_gr.platforms.mlu.platform import MLUGRPlatform

    original_check = MLUGRPlatform.check_and_update_gr_config
    resolved_workers = []

    def observe(platform, config):
        resolved_workers.append(config.parallel_config.worker_cls)
        original_check(platform, config)

    with patch.object(MLUGRPlatform, "check_and_update_gr_config", observe):
        for requested, expected in profiles:
            args = EngineArgs(
                **engine_options(model),
                worker_cls=requested,
                additional_config={
                    "vllm_gr": {
                        "gr": {"beam_width": [4, 4, 4], "candidate_width": [4, 4, 4]},
                    },
                },
            )
            try:
                args.create_engine_config()
            except ValueError as error:
                require(str(error) == _GR_REJECTION, str(error))
                require(resolved_workers[-1] == expected, f"Unexpected Worker for {requested}")
            else:
                raise RuntimeError("GR Beam accepted a configuration without a canonical table")
    return dict(zip((requested for requested, _ in profiles), resolved_workers, strict=True))


def observe_batch_queue() -> dict[str, str | int | None]:
    from vllm.v1.engine.core import EngineCore

    native_method = unwrap(EngineCore.step_with_batch_queue)
    # The live step can differ from the class method after patching.
    frame: FrameType | None = sys._getframe(1)
    while frame is not None:
        core = frame.f_locals.get("self")
        if isinstance(core, EngineCore):
            step = unwrap(core.step_fn)
            queue = core.batch_queue
            return {
                "core_batch_queue_method": (
                    f"{native_method.__module__}.{native_method.__qualname__}"
                ),
                "live_batch_queue_step": f"{step.__module__}.{step.__qualname__}",
                "live_batch_queue_maxlen": queue.maxlen if queue is not None else None,
                "live_batch_queue_size": core.batch_queue_size,
                "live_scheduler": qualified_class_name(type(core.scheduler)),
            }
        frame = frame.f_back
    raise RuntimeError(
        "Startup probe requires UniProcExecutor to run the synchronous Worker RPC "
        "on the same Python stack as the live EngineCore"
    )


def qualified_class_name(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def observe_worker(wrapper) -> dict:
    from vllm.config import set_current_vllm_config
    from vllm.platforms import current_platform
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.selector import AttentionSelectorConfig

    worker = getattr(wrapper, "worker", wrapper)
    runner = worker.model_runner
    config = runner.vllm_config
    geometry = AttentionSelectorConfig(
        head_size=config.model_config.get_head_size(),
        dtype=config.model_config.dtype,
        kv_cache_dtype=config.cache_config.cache_dtype,
        block_size=config.cache_config.block_size,
    )
    with set_current_vllm_config(config):
        delegated = {
            name: current_platform.get_attn_backend_cls(backend, geometry, num_heads=16)
            for name, backend in (("auto", None), ("custom", AttentionBackendEnum.CUSTOM))
        }
    scheduler = config.scheduler_config.get_scheduler_cls()
    schedule = scheduler.schedule

    return {
        "worker": qualified_class_name(type(worker)),
        "runner": qualified_class_name(type(runner)),
        "platform": qualified_class_name(type(current_platform)),
        "device": str(runner.device),
        "pid": os.getpid(),
        "start_method": multiprocessing.get_start_method(),
        **observe_batch_queue(),
        "batch_queue_capacity": config.max_concurrent_batches,
        "resolved_scheduler": qualified_class_name(scheduler),
        "resolved_schedule_method": f"{schedule.__module__}.{schedule.__qualname__}",
        "attention": sorted(
            {
                qualified_class_name(group.backend)
                for groups in runner.attn_groups
                for group in groups
            }
        ),
        "delegated_attention": delegated,
    }


class P1ProbeExtension:
    p1_observe_worker = observe_worker


def _worker_extension_path() -> str:
    if __spec__ is not None:
        module = __spec__.name
    elif __name__ == "__main__":
        module = Path(__file__).stem
    else:
        module = __name__
    return f"{module}.{P1ProbeExtension.__name__}"


def run_engine(model: Path, prompt: str, *, use_gr_worker: bool) -> dict:
    from vllm import LLM, SamplingParams

    options = engine_options(model)
    options["worker_extension_cls"] = _worker_extension_path()
    if use_gr_worker:
        # The native CUSTOM slot here carries no GR marker. The process-level
        # platform replacement must still preserve the vendor's response.
        options.update(worker_cls=_GR_WORKER, attention_config={"backend": "CUSTOM"})
    engine = LLM(**options)
    try:
        (report,) = engine.collective_rpc("p1_observe_worker", timeout=30)
        expected = (
            (_GR_WORKER, _GR_RUNNER, _GR_PLATFORM)
            if use_gr_worker
            else (_NATIVE_WORKER, _NATIVE_RUNNER, _NATIVE_PLATFORM)
        )
        actual = (report["worker"], report["runner"], report["platform"])
        require(actual == expected, f"Expected {expected}, got {actual}")
        require(report["pid"] != os.getpid(), "The Worker did not boot in a spawned EngineCore")
        require(
            report["start_method"] == "spawn", f"Unexpected start method {report['start_method']}"
        )
        require(
            report["device"].partition(":")[0] == "mlu",
            f"Unexpected Worker device {report['device']}",
        )
        require(
            report["batch_queue_capacity"] == 2, "The native BatchQueue did not resolve two slots"
        )
        live_maxlen, live_size = report["live_batch_queue_maxlen"], report["live_batch_queue_size"]
        require(
            live_maxlen == live_size == 2,
            f"Expected a live two-slot BatchQueue, got maxlen={live_maxlen}, size={live_size}",
        )
        require(
            report["live_scheduler"] == report["resolved_scheduler"],
            f"Unexpected live_scheduler: {report['live_scheduler']}, "
            f"expected {report['resolved_scheduler']}",
        )
        require(
            report["live_batch_queue_step"] == report["core_batch_queue_method"],
            f"Unexpected live BatchQueue step: {report['live_batch_queue_step']}, "
            f"expected {report['core_batch_queue_method']}",
        )
        require(bool(report["attention"]), "The native model has no initialized attention groups")

        params = SamplingParams(temperature=0, max_tokens=3, ignore_eos=True, logprobs=1)
        (output,) = engine.generate([prompt], params, use_tqdm=False)
        (completion,) = output.outputs
        require(len(completion.token_ids) == 3, f"Unexpected generation: {completion.token_ids}")
        require(
            completion.finish_reason == "length", f"Unexpected finish: {completion.finish_reason}"
        )
        logprob = float(completion.cumulative_logprob)
        require(math.isfinite(logprob), f"Non-finite native cumulative logprob {logprob}")
        result = {**report, "token_ids": list(completion.token_ids), "logprob": logprob}
    except BaseException:
        # Keep the original probe failure if the Worker cannot shut down cleanly.
        with suppress(Exception):
            engine.llm_engine.engine_core.shutdown(timeout=20)
        raise
    engine.llm_engine.engine_core.shutdown(timeout=20)
    return result


def verify_marker_selection(model: Path) -> None:
    import torch
    from vllm.config import set_current_vllm_config
    from vllm.engine.arg_utils import EngineArgs
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.selector import AttentionSelectorConfig

    from vllm_gr.config import GRAttentionBackend, GRConfig
    from vllm_gr.platforms.mlu.platform import MLUGRPlatform

    config = EngineArgs(**engine_options(model)).create_engine_config()
    GRConfig(attention_backend=GRAttentionBackend.CUSTOM).write_to_vllm_config(config)
    geometry = AttentionSelectorConfig(128, torch.bfloat16, "auto", 16)
    with set_current_vllm_config(config):
        require(
            MLUGRPlatform.get_attn_backend_cls(AttentionBackendEnum.CUSTOM, geometry, num_heads=16)
            == "vllm_gr.v1.attention.backends.beam_attn_mlu.MLUBeamAttentionBackend",
            "GR CUSTOM must select the built-in MLU Beam backend",
        )


def run(model: Path, prompt: str, image_digest: str | None) -> dict:
    import vllm.platforms
    from vllm.plugins import load_general_plugins
    from vllm_mlu.platforms.mlu import MLUPlatform

    from vllm_gr.platforms import get_current_gr_platform
    from vllm_gr.platforms.mlu.platform import MLUGRPlatform
    from vllm_gr.plugin import initialize_runtime

    require((model / "config.json").is_file(), f"Expected a local model snapshot at {model}")
    origins = check_installed_origins()
    # GRLLM may initialize GR before vLLM enumerates the general plugins.
    initialize_runtime()
    load_general_plugins()
    platform = get_current_gr_platform()
    require(type(platform) is MLUGRPlatform, f"Unexpected GR platform {type(platform)}")
    require(
        type(vllm.platforms.current_platform) is MLUPlatform, "Frontend native platform changed"
    )
    versions = platform.check_environment()
    verify_marker_selection(model)
    rejected = verify_config_rejection(
        model, (("auto", _GR_WORKER), (_NATIVE_WORKER, _NATIVE_WORKER))
    )
    native = run_engine(model, prompt, use_gr_worker=False)
    integrated = run_engine(model, prompt, use_gr_worker=True)
    for field in (
        "attention",
        "delegated_attention",
        "resolved_scheduler",
        "resolved_schedule_method",
        "core_batch_queue_method",
        "live_batch_queue_step",
        "token_ids",
    ):
        require(native[field] == integrated[field], f"Native and P1 results differ for {field}")
    require(
        math.isclose(native["logprob"], integrated["logprob"], abs_tol=1e-3),
        "Native and P1 cumulative logprobs differ",
    )
    return {
        "status": "passed",
        "package_origins": origins,
        "runtime_versions": versions,
        "image_digest": image_digest,
        "beam_startup_rejected": rejected,
        "native": native,
        "p1": integrated,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="Verified local model snapshot")
    parser.add_argument(
        "--installed-origin-only",
        action="store_true",
        help="Verify wheel imports without starting an engine",
    )
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--image-digest")
    parser.add_argument("--device-ops", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--device-index", type=int, choices=[0], default=0, help=argparse.SUPPRESS)
    inputs = parser.parse_args()
    if inputs.model is None and not inputs.installed_origin_only:
        parser.error("--model is required unless --installed-origin-only is set")
    stdout_fd = sys.stdout.fileno()
    sys.stdout.flush()
    with os.fdopen(os.dup(stdout_fd), "w", encoding="utf-8") as report_stream:
        # Keep native import, Worker, and exit diagnostics away from the report.
        os.dup2(sys.stderr.fileno(), stdout_fd)
        if inputs.installed_origin_only:
            report = {"status": "passed", "package_origins": check_installed_origins()}
        else:
            report = run(inputs.model.resolve(), inputs.prompt, inputs.image_digest)
        print(json.dumps(report, allow_nan=False), file=report_stream)


if __name__ == "__main__":
    main()
