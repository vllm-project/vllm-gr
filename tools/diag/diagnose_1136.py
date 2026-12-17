# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""From the vllm-gr checkout run python3 tools/diag/diagnose_1136.py.

Use GR1136_MODES=plain,progress,boundary,ops,blocking for a bounded number of starts.
Each mode runs in a fresh child. Only startup is tested. No Recall result is emitted.
"""

import functools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))


def log(message):
    print(f"GR1136 {message}", file=sys.stderr, flush=True)


def install(mode):
    import torch
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager

    from vllm_gr.v1.attention.backends import beam_attn_gpu as ops
    from vllm_gr.v1.worker.cuda.v2.gpu_prefill_graph_runner_v2 import (
        GRPrefillCudaGraphManager,
    )

    attempt = 0
    layer = 0
    active = False

    # Each slot is written once on the compute stream. After a sticky CUDA
    # fault, inspect only the host buffer. A missing marker is an upper bound
    # on progress, not proof that the preceding kernel was at fault.
    marks = []
    if mode == "progress":
        host = torch.zeros(512, dtype=torch.int32, pin_memory=True)
        one = torch.ones(1, device="cuda", dtype=torch.int32)
        torch.accelerator.synchronize()

    def progress(name):
        if mode != "progress":
            return
        index = len(marks)
        if index < host.numel():
            marks.append(f"pass={attempt} layer={layer} after={name}")
            host[index : index + 1].copy_(one, non_blocking=True)

    def sync(name):
        if mode == "progress":
            progress(name)
            return
        tag = f"pass={attempt} layer={layer} after={name}"
        try:
            torch.accelerator.synchronize()
        except Exception:
            log(f"FAIL {tag}")
            raise
        log(f"OK {tag}")

    old_capture = CudaGraphManager.capture

    @functools.wraps(old_capture)
    def capture(self, create_forward_fn, *args, **kwargs):
        def factory(desc, warmup):
            nonlocal attempt, layer
            target = (
                isinstance(self, GRPrefillCudaGraphManager)
                and desc.cg_mode.name == "FULL"
                and desc.num_tokens == 22808
                and desc.num_reqs == 4
            )
            if not target:
                return create_forward_fn(desc, warmup=warmup)
            if warmup:
                attempt += 1
                layer = 0
                sync("previous_work")
                if mode != "progress":
                    free, total = torch.accelerator.get_memory_info()
                    log(
                        f"memory free={free} total={total} reserved={torch.accelerator.memory_reserved()}"
                    )
            forward = create_forward_fn(desc, warmup=warmup)
            sync("warmup_inputs" if warmup else "capture_inputs")
            if not warmup:
                return forward

            def run(*a, **kw):
                nonlocal active
                active = True
                try:
                    result = forward(*a, **kw)
                    sync("warmup_forward")
                    return result
                finally:
                    active = False

            return run

        try:
            return old_capture(self, factory, *args, **kwargs)
        except Exception:
            if mode == "progress" and marks:
                flags = host[: len(marks)].tolist()
                count = flags.index(0) if 0 in flags else len(flags)
                last = marks[count - 1] if count else "none"
                pending = marks[count] if count < len(marks) else "none"
                log(f"markers={count}/{len(marks)} completed=[{last}] pending=[{pending}]")
            raise

    CudaGraphManager.capture = capture

    def bracket(name):
        original = getattr(ops, name)

        @functools.wraps(original)
        def checked(*args, **kwargs):
            nonlocal layer
            if not active or torch.cuda.is_current_stream_capturing():
                return original(*args, **kwargs)
            if name == "reshape_and_cache":
                layer += 1
                sync("pre_cache")
            if name == "flash_attn_varlen_func":
                sync("pre_flash")
                if mode == "ops" and layer <= 1:
                    table = kwargs["block_table"]
                    log(
                        f"FA={kwargs.get('fa_version')} q={tuple(kwargs['q'].shape)} "
                        f"k={tuple(kwargs['k'].shape)} strides={kwargs['k'].stride()} "
                        f"q_offsets={kwargs['cu_seqlens_q'].tolist()} "
                        f"kv_lengths={kwargs['seqused_k'].tolist()} "
                        f"table={tuple(table.shape)} pages={torch.aminmax(table)}"
                    )
            result = original(*args, **kwargs)
            sync(name)
            return result

        setattr(ops, name, checked)

    if mode in ("ops", "progress"):
        for name in ("reshape_and_cache", "flash_attn_varlen_func", "prefill_attention"):
            bracket(name)


class StartupDone(Exception):
    pass


def child(mode):
    from benchmarks.beam_search import measure_onerec_recall as bench

    def done(*args, **kwargs):
        raise StartupDone

    if mode in ("boundary", "ops", "progress"):
        install(mode)
    bench.infer_recall_task = done
    try:
        bench.main()
    except StartupDone:
        log(f"startup completed mode={mode}")
        return
    raise RuntimeError("The gate never reached inference")


def main():
    # Reuse the gate's model revision, input prep, environment and CLI arguments.
    from tests.e2e import beam_recall_gate as gate

    modes = os.environ.get("GR1136_MODES", "plain,boundary,ops,blocking").split(",")
    if not 1 <= len(modes) <= 80 or set(modes) - {
        "plain",
        "boundary",
        "ops",
        "blocking",
        "progress",
        "memcheck",
        "initcheck",
    }:
        raise ValueError("Expected 1-80 comma-separated diagnostic modes")
    out = Path(os.environ.get("GR1136_OUTPUT", "gr1136_results")).resolve()
    out.mkdir(exist_ok=False, parents=True)
    os.environ["V1_RECALL_OUTPUT_DIR"] = str(out)
    os.environ["V1_RECALL_GPU_MEMORY_UTILIZATION"] = "0.7"
    os.environ["V1_RECALL_PREFILL_TOKEN_BUCKETS"] = "12288 16384 22808"
    launch = gate._run_logged
    failures = []
    results = []
    sanitizer = shutil.which("compute-sanitizer")
    if sanitizer is None:
        for path in Path("/usr/local").glob("cuda*/compute-sanitizer/compute-sanitizer"):
            if path.is_file() and os.access(path, os.X_OK):
                sanitizer = str(path)
                break
    log(f"sanitizer={sanitizer}")

    def start(command, env, log_path):
        if command[1:3] != ["-m", "benchmarks.beam_search.measure_onerec_recall"]:
            raise ValueError("Unexpected gate command")
        for i, mode in enumerate(modes, 1):
            tag = f"{i:02d}-{mode}"
            args = [command[0], str(Path(__file__).resolve()), mode, *command[3:]]
            # Keep inputs shared, but avoid inheriting files from a failed child.
            for key in ("--constraint-artifact", "--result-dir"):
                k = args.index(key) + 1
                path = Path(args[k])
                args[k] = str(path.with_name(tag + "-" + path.name))
            settings = env.copy()
            settings.pop("CUDA_LAUNCH_BLOCKING", None)
            if mode == "blocking":
                settings["CUDA_LAUNCH_BLOCKING"] = "1"
            if mode in ("memcheck", "initcheck"):
                if sanitizer is None:
                    log(f"skipped {tag}: compute-sanitizer unavailable")
                    results.append({"attempt": tag, "status": "unavailable"})
                    continue
                args = [
                    "timeout",
                    "--signal=TERM",
                    "--kill-after=30s",
                    "900s",
                    sanitizer,
                    "--tool",
                    mode,
                    "--target-processes",
                    "all",
                    "--error-exitcode",
                    "86",
                    "--print-limit",
                    "30",
                    *args,
                ]
            log(f"starting {tag}")
            started = time.monotonic()
            status = 0
            try:
                launch(args, settings, out / f"{tag}.log")
            except subprocess.CalledProcessError as exc:
                status = exc.returncode
                failures.append((tag, exc.returncode))
                log(f"failed {tag} status={exc.returncode}")
                text = (out / f"{tag}.log").read_text(errors="replace")
                if (
                    mode not in ("memcheck", "initcheck")
                    and "illegal memory access" not in text
                    and "CUDA_ERROR_ILLEGAL_ADDRESS" not in text
                ):
                    raise
            finally:
                results.append(
                    {
                        "attempt": tag,
                        "exit_status": status,
                        "seconds": round(time.monotonic() - started, 3),
                    }
                )
                (out / "attempts.json").write_text(json.dumps(results, indent=2) + "\n")
        raise StartupDone

    gate._run_logged = start
    try:
        with tempfile.TemporaryDirectory(prefix="gr1136-") as tmp:
            gate.run_recall(Path(tmp), device="cuda")
    except StartupDone:
        log(f"finished {len(modes)} starts, failures={failures}")
        return int(bool(failures))
    finally:
        gate._run_logged = launch
    raise RuntimeError("No startup process launched")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.exit(main())
    child(sys.argv.pop(1))
