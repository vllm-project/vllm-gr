# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Diagnostic launcher for vllm-gr#1136: the Recall benchmark's engine startup only.

Selected only by ``tools/diag/issue1136/run_startup_loop.py``; product code never
imports it. It runs the unmodified ``benchmarks.beam_search.measure_onerec_recall``
``main()`` with the Decode benchmark gate's arguments, then stops at the first
inference call, i.e. right after ``GRLLM`` finished startup (model load, the
optional profiling pass, real graph capture and Decode graph capture).

Environment:
    DIAG1136_OUT     Directory for per-attempt diagnostics (required).
    DIAG1136_KV      ``auto`` (unchanged), ``fixed`` or ``extensible``.
    DIAG1136_MODE    ``plain``: no additional device synchronization.
                     ``trace``: host-side timestamps and free memory around the
                     Prefill FULL graph capture steps.
                     ``layersync``: ``trace`` plus a device synchronize after each
                     eager Prefill attention call, naming the layer.
                     ``blocking``: like ``plain``; the loop sets CUDA_LAUNCH_BLOCKING=1.

Exit codes:
    0  startup completed.
    3  startup raised. The traceback and the allocator's host-side state are in
       ``DIAG1136_OUT/failure.json`` and, when available, ``memory_snapshot.pickle``.
    4  ``main()`` returned without reaching the inference call.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from functools import partial
from pathlib import Path
from types import SimpleNamespace

EXIT_STARTUP_FAILED = 3
EXIT_NOT_REACHED = 4
_MARKER = "DIAG1136"
MODES = ("plain", "trace", "layersync", "blocking")
_MEMORY_KEYS = (
    "allocated_bytes.all.current",
    "reserved_bytes.all.current",
    "active_bytes.all.current",
    "requested_bytes.all.current",
    "num_alloc_retries",
    "num_device_alloc",
    "num_device_free",
    "num_sync_all_streams",
    "num_ooms",
)


class _StartupDone(Exception):
    """Raised at the first inference call to leave the benchmark after startup."""


def _log(message: str) -> None:
    millis = int(time.time() * 1000)
    stamp = f"{time.strftime('%H:%M:%S', time.localtime(millis // 1000))}.{millis % 1000:03d}"
    print(f"{_MARKER} {stamp} {message}", file=sys.stderr, flush=True)


def _observe_kv(requested: str) -> None:
    """Read the resolved worker config before each pass, including failed starts."""
    from vllm_gr.v1.worker.cuda.v2 import gpu_prefill_graph_runner_v2 as prefill

    _log(f"GR_MODULE {prefill.__file__}")
    manager = prefill.GRPrefillCudaGraphManager
    original = manager.capture

    def capture(self, *args, **kwargs):
        enabled = self.runner.vllm_config.cache_config.enable_extensible_kv_cache
        actual = "extensible" if enabled else "fixed"
        _log(f"KV_CAPTURE requested={requested} actual={actual}")
        if enabled is not (requested == "extensible"):
            raise RuntimeError(f"KV mode mismatch: requested {requested}, got {enabled!r}")
        return original(self, *args, **kwargs)

    manager.capture = capture


def _failure_state(out: Path, error: BaseException) -> dict[str, object]:
    """Collect what the host can still report after a device fault (no device calls)."""
    info: dict[str, object] = {
        "error_type": type(error).__name__,
        "error": str(error)[:4000],
        "traceback": traceback.format_exc()[-24000:],
    }
    try:
        import torch

        if torch.cuda.is_initialized():
            stats = torch.accelerator.memory_stats()
            info["memory"] = {key: stats.get(key) for key in _MEMORY_KEYS}
            try:
                torch.cuda.memory._dump_snapshot(str(out / "memory_snapshot.pickle"))
                info["memory_snapshot"] = "memory_snapshot.pickle"
            except Exception as snapshot_error:  # noqa: BLE001
                info["memory_snapshot_error"] = repr(snapshot_error)[:300]
    except Exception as dump_error:  # noqa: BLE001
        info["dump_error"] = repr(dump_error)[:300]
    try:
        (out / "failure.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    except OSError as write_error:
        info["write_error"] = repr(write_error)[:300]
    return info


def main() -> int:
    if "DIAG1136_OUT" not in os.environ:
        print("DIAG1136_OUT is required", file=sys.stderr)
        return 2
    out = Path(os.environ["DIAG1136_OUT"])
    out.mkdir(parents=True, exist_ok=True)
    mode = os.environ.get("DIAG1136_MODE", "plain")
    if mode not in MODES:
        print(f"Unknown DIAG1136_MODE {mode!r}", file=sys.stderr)
        return 2

    # The gate runs `python -m benchmarks...` from the repository root; a script
    # run by path has to put that root on sys.path itself.
    repo_root = os.getcwd()
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    from benchmarks.beam_search import measure_onerec_recall as benchmark

    kv = os.environ.get("DIAG1136_KV", "auto")
    if kv not in ("auto", "fixed", "extensible"):
        raise ValueError(f"Invalid KV mode {kv!r}")
    if kv != "auto" or mode in ("trace", "layersync"):
        # The benchmark imports vllm_gr.entrypoints.gr inside main(), after its own
        # imports and data loading. Install the hooks right after that import so
        # plain and instrumented runs share everything before the engine exists.
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import builtins

        import instrument

        original_import = builtins.__import__

        def importing(name, globals=None, locals=None, fromlist=(), level=0):
            module = original_import(name, globals, locals, fromlist, level)
            if name == "vllm_gr.entrypoints.gr" and globals is vars(benchmark):
                builtins.__import__ = original_import
                if mode in ("trace", "layersync"):
                    instrument.install(mode)
                if kv != "auto":
                    _observe_kv(kv)
                    # Only the benchmark's local GRLLM binding gets the override.
                    return SimpleNamespace(
                        GRLLM=partial(module.GRLLM, enable_extensible_kv_cache=kv == "extensible")
                    )
            return module

        builtins.__import__ = importing

    def stop_after_startup(*args, **kwargs):
        raise _StartupDone

    benchmark.infer_recall_task = stop_after_startup

    _log(f"STARTUP_BEGIN mode={mode} kv={kv} pid={os.getpid()}")
    started = time.perf_counter()
    try:
        benchmark.main()
    except _StartupDone:
        _log(f"STARTUP_OK mode={mode} elapsed_s={time.perf_counter() - started:.1f}")
        return 0
    except BaseException as error:  # noqa: BLE001
        info = _failure_state(out, error)
        _log(
            f"STARTUP_FAILED mode={mode} elapsed_s={time.perf_counter() - started:.1f} "
            f"type={info['error_type']} error={str(info['error']).splitlines()[0][:200]}"
        )
        print(str(info["traceback"]), file=sys.stderr, flush=True)
        return EXIT_STARTUP_FAILED
    _log(f"STARTUP_NOT_REACHED mode={mode}")
    return EXIT_NOT_REACHED


if __name__ == "__main__":
    raise SystemExit(main())
