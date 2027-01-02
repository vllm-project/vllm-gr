# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Repeat the Decode benchmark's engine startup to reproduce vllm-gr#1136 on L4.

Diagnostic CI entry; product code never imports it. Each attempt starts the same
benchmark process as ``tests/e2e/beam_recall_gate.py`` (group ``sid2pid``: tasks
video, ad, label_cond, interactive) with the gate's arguments and environment, but
``startup_only.py`` leaves it right after ``GRLLM`` finished startup. The job log
gets one ``ATTEMPT`` line per run plus the tail of every failing attempt; the
complete per-attempt logs and ``summary.json`` are uploaded as artifacts.

Modes rotate one attempt at a time:

    plain      the CI command, stopped after startup (no instrumentation)
    trace      host-side timestamps and free memory around each Prefill FULL step
    layersync  trace, plus a device synchronize after every eager Prefill
               attention call; the last ``LAYER_SYNC_BEGIN`` without ``_OK``
               names the layer whose attention or preceding piece faulted
    blocking   CUDA_LAUNCH_BLOCKING=1, so the traceback names the launching call

``--sanitizer-attempts N`` runs N attempts right after the first one under the
CUDA Compute Sanitizer (``compute-sanitizer``, plain mode, one tool per
attempt: memcheck, then initcheck) and uploads ``sanitizer-<tool>.<pid>.log``.
memcheck reports an out-of-bounds access whether or not it faults, so it can
name the faulting kernel in a run that passes. Without the binary, or when it
fails to start the benchmark, the attempts run without it.

Example (the optional instrumented loop)::

    python3 tools/diag/issue1136/run_startup_loop.py
        --modes plain,trace,layersync,blocking --sanitizer-attempts 2
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import regex as re

REPO_ROOT = Path(__file__).resolve().parents[3]
MARKER = "DIAG1136"
LAUNCHER = Path(__file__).resolve().parent / "startup_only.py"
GATE_GROUP = "sid2pid"
GATE_TASKS = ("video", "ad", "label_cond", "interactive")
DEFAULT_MODEL = "OpenOneRec/OneRec-1.7B"
DEFAULT_REVISION = "cc4d0b5b7294ecf75e40be1c77fa6b7d284bb84b"
MODES = ("plain", "trace", "layersync", "blocking")
SANITIZER_TOOLS = ("memcheck", "initcheck")

_ILLEGAL = re.compile(r"illegal memory access|CUDA_ERROR_ILLEGAL_ADDRESS|cudaErrorIllegalAddress")
_OUT_OF_MEMORY = re.compile(r"OutOfMemoryError|CUDA out of memory|cudaErrorMemoryAllocation")
_ASSERT = re.compile(r"device-side assert")
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
# A raw attempt log starts with the logger's own timestamp; a Buildkite job log
# prefixes each line with its receipt time. Both forms parse, as does a bare
# receipt time (vLLM's traceback lines carry no logger timestamp).
_TIME_TAIL = r"(\d\d):(\d\d):(\d\d)[.,](\d{1,3})"
_BUILDKITE_TIME = r"^(?:\d\d:\d\d:\d\d(?:\.\d{1,3})?Z? )?"
_BENCH_TIME = re.compile(_BUILDKITE_TIME + r"\d{4}-\d\d-\d\d " + _TIME_TAIL)
_DIAG_TIME = re.compile(_BUILDKITE_TIME + r"DIAG1136 " + _TIME_TAIL)
_RECEIPT_TIME = re.compile(r"^" + _TIME_TAIL + r"Z? ")
_DIAG_LINE = re.compile(r"(?:^|\s)DIAG1136 \S+ (.*)$")
_STARTUP_OK = re.compile(r"^DIAG1136 \S+ STARTUP_OK", re.MULTILINE)
_INTERESTING = re.compile(
    r"DIAG1136 \S+ (?!LAYER_SYNC)"
    r"|Capturing GR Prefill FULL graph"
    r"|Graph capturing finished"
    r"|GR V2 graph memory"
    r"|Available KV cache memory"
    r"|GPU KV cache size"
    r"|Extended KV cache"
    r"|effective prefill FA"
    r"|CUDA_VISIBLE_DEVICES=.*NVIDIA L4"
    r"|CUDA graph pool memory"
    r"|torch\.compile took"
    r"|Traceback \(most recent"
    r"|illegal memory access"
    r"|cuCtxSynchronize"
    r"|CUDA error"
    r"|OutOfMemoryError"
    r"|COMPUTE-SANITIZER"
    r"|ERROR SUMMARY"
)
# Compute Sanitizer output: every line starts with "=========", an error block
# with a header, and the first detail line of a block names the kernel. initcheck
# details also start with "Uninitialized", so the header names the memory space.
_SANITIZER_PREFIX = "========= "
_SANITIZER_HEADER = re.compile(
    r"(Invalid |Uninitialized __\w+__ (read|write)|Misaligned |Program hit error"
    r"|Hardware exception|Race reported|Barrier error|Divide by zero|Leaked )"
)
_SANITIZER_WHERE = re.compile(r"at 0x[0-9a-f]+ in (.+)")
_SANITIZER_API = re.compile(r"on API call '([^']+)'")
_SANITIZER_DETAIL = re.compile(r"(Address |and is |Uninitialized value was created|Error: )")
_SANITIZER_SUMMARY = re.compile(r"ERROR SUMMARY: (\d+) errors?")
_SANITIZER_HOST_FRAME = re.compile(r"^=+ +Host Frame")
# The binary exists but cannot run this benchmark (unsupported option, driver
# mismatch, permissions): the attempt log shows the failure before any engine.
_SANITIZER_FATAL = re.compile(
    r"Compute Sanitizer API fatal|Compute Sanitizer failed|compute-sanitizer: error"
    r"|Unrecognized option|usage: compute-sanitizer",
    re.IGNORECASE,
)
_KEY_GPU_LINES = re.compile(
    r"^(Driver Version|CUDA Version|VBIOS Version|Product Name|GPU UUID|Serial Number"
    r"|Board Part Number|Module Serial Number|Image Version|GSP Firmware Version"
    r"|Current *:|Max *:|Applications Clocks *:|Default Applications Clocks *:"
    r"|Performance State|Idle *:|SW Power Cap|HW Slowdown|SW Thermal Slowdown"
    r"|HW Thermal Slowdown|HW Power Brake Slowdown|Sync Boost|Sanity Checks|Memory *:)"
)


def _log(message: str) -> None:
    print(f"{MARKER} {time.strftime('%H:%M:%S')} {message}", flush=True)


def _command_output(args: list[str], limit: int = 6000) -> str:
    try:
        done = subprocess.run(args, capture_output=True, text=True, timeout=120, check=False)
    except (OSError, subprocess.SubprocessError) as error:
        return f"unavailable: {error}"
    return (done.stdout + done.stderr)[:limit]


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _seconds(line: str) -> float | None:
    match = _DIAG_TIME.match(line) or _BENCH_TIME.match(line) or _RECEIPT_TIME.match(line)
    if not match:
        return None
    hour, minute, second = (int(group) for group in match.groups()[:3])
    millis = int(match.group(4).ljust(3, "0"))
    return hour * 3600 + minute * 60 + second + millis / 1000


def _cpu_stat() -> dict[str, int]:
    for path in (Path("/sys/fs/cgroup/cpu.stat"), Path("/sys/fs/cgroup/cpu/cpu.stat")):
        values: dict[str, int] = {}
        for line in _read(path).splitlines():
            fields = line.split()
            if len(fields) == 2 and fields[1].isdigit():
                values[fields[0]] = int(fields[1])
        if values:
            return values
    return {}


def _cpu_delta(before: dict[str, int], after: dict[str, int]) -> dict[str, int]:
    return {
        key: after.get(key, 0) - before.get(key, 0)
        for key in ("nr_throttled", "throttled_usec", "throttled_time", "nr_periods")
    }


def _loadavg() -> str:
    return " ".join(_read(Path("/proc/loadavg")).split()[:3])


def _gpu_sample() -> str:
    return " ".join(
        _command_output(
            [
                "nvidia-smi",
                "--query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw,"
                "clocks_throttle_reasons.active,memory.used",
                "--format=csv,noheader",
            ],
            limit=300,
        ).split()
    )


def snapshot_environment(out_dir: Path) -> None:
    uname = os.uname()
    lines = [
        f"time_utc={datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"hostname={uname.nodename}",
        f"kernel={uname.release}",
        f"cwd={Path.cwd()}",
        f"commit={_command_output(['git', 'rev-parse', 'HEAD'], 80).strip()}",
        f"cpu_count={os.cpu_count()} loadavg={_loadavg()}",
        f"cgroup_cpu_max={_read(Path('/sys/fs/cgroup/cpu.max')).strip()}",
        f"python={sys.version.split()[0]}",
        _command_output(
            [
                sys.executable,
                "-c",
                "import torch, vllm; print('torch', torch.__version__, "
                "'cuda', torch.version.cuda, 'vllm', vllm.__version__)",
            ],
            300,
        ).strip(),
    ]
    meminfo = _read(Path("/proc/meminfo")).splitlines()
    lines.extend(line for line in meminfo if "MemAvailable" in line)
    full = _command_output(["nvidia-smi", "-q"], limit=200000)
    lines.extend(line.strip() for line in full.splitlines() if _KEY_GPU_LINES.match(line.strip()))
    (out_dir / "environment.txt").write_text("\n".join(lines) + "\n\n" + full, encoding="utf-8")
    _log("ENVIRONMENT " + " | ".join(line.strip() for line in lines if line))


def cold_environment(root: Path) -> dict[str, str]:
    """Isolate compiler state without touching shared caches or model files."""
    return {
        "VLLM_CACHE_ROOT": str(root / "vllm"),
        "TORCHINDUCTOR_CACHE_DIR": str(root / "inductor"),
        "TRITON_CACHE_DIR": str(root / "triton"),
        "FLASHINFER_WORKSPACE_BASE": str(root / "flashinfer"),
        "CUDA_CACHE_PATH": str(root / "cuda"),
    }


def find_sanitizer(explicit: str | None) -> str | None:
    """The Compute Sanitizer binary to run the benchmark with, or None."""
    if explicit:
        return explicit if os.access(explicit, os.X_OK) and Path(explicit).is_file() else None
    found = shutil.which("compute-sanitizer")
    if found:
        return found
    candidates = [
        path
        for pattern in ("cuda*/bin/compute-sanitizer", "cuda*/compat/compute-sanitizer")
        for path in sorted(Path("/usr/local").glob(pattern))
    ]
    return str(candidates[0]) if candidates else None


def sanitizer_command(
    tool: str, sanitizer: str, command: list[str], attempt_dir: Path
) -> list[str]:
    """Wrap the benchmark command so the sanitizer checks the launcher's process."""
    return [
        sanitizer,
        "--tool",
        tool,
        # The benchmark runs the engine in its own process (see gate_environment).
        "--target-processes",
        "application-only",
        # Keep the application alive after an error so one run lists them all.
        "--destroy-on-device-error",
        "kernel",
        "--error-exitcode",
        "88",
        "--print-limit",
        "400",
        "--show-backtrace",
        "all",
        "--log-file",
        str(attempt_dir / f"sanitizer-{tool}.%p.log"),
        *command,
    ]


def parse_sanitizer(text: str) -> dict[str, object]:
    """Count the error blocks of one Compute Sanitizer log by kind and kernel."""
    kinds: dict[str, int] = {}
    kernels: dict[str, int] = {}
    first: list[str] = []
    reported: int | None = None
    in_first = False
    for raw in text.splitlines():
        if not raw.startswith(_SANITIZER_PREFIX):
            continue
        line = raw[len(_SANITIZER_PREFIX) :].strip()
        summary = _SANITIZER_SUMMARY.fullmatch(line)
        if summary:
            reported = int(summary.group(1))
            continue
        if _SANITIZER_HEADER.match(line):
            kinds[line] = kinds.get(line, 0) + 1
            in_first = not first
            if in_first:
                first.append(line)
            api = _SANITIZER_API.search(line)
            if api:
                kernels[api.group(1)] = kernels.get(api.group(1), 0) + 1
            continue
        where = _SANITIZER_WHERE.search(line)
        if where:
            kernel = where.group(1).strip()
            kernels[kernel] = kernels.get(kernel, 0) + 1
            if in_first and len(first) < 2:
                first.append(line)
            continue
        if in_first and _SANITIZER_DETAIL.search(line) and len(first) < 6:
            first.append(line)

    def top(counts: dict[str, int]) -> dict[str, int]:
        ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        return dict(ranked[:8])

    return {
        "errors": reported if reported is not None else sum(kinds.values()),
        "kinds": top(kinds),
        "kernels": top(kernels),
        "first": " | ".join(first),
    }


def sanitizer_report(tool: str, attempt_dir: Path, out_dir: Path) -> dict[str, object] | None:
    """Summarize the sanitizer logs of one attempt; None when it wrote none."""
    logs = sorted(attempt_dir.glob(f"sanitizer-{tool}.*.log"))
    if not logs:
        return None
    merged = "\n".join(_read(log) for log in logs)
    report = parse_sanitizer(merged)
    report["tool"] = tool
    report["logs"] = [str(log.relative_to(out_dir)) for log in logs]
    return report


def sanitizer_excerpt(log: Path, limit: int = 160) -> list[str]:
    """The start of a sanitizer log without host frames, for the job log."""
    lines = []
    for raw in _read(log).splitlines():
        if not raw.strip() or _SANITIZER_HOST_FRAME.match(raw):
            continue
        body = raw[len(_SANITIZER_PREFIX) :] if raw.startswith(_SANITIZER_PREFIX) else raw
        lines.append(body.strip())
    return lines[:limit]


def prepare_inputs(work: Path) -> tuple[Path, Path]:
    """Build the sid2pid triples with the gate's two converters, once per job."""
    sys.path.insert(0, str(REPO_ROOT))
    from tests.helpers.datasets import download_datasets

    dataset = download_datasets()
    catalog = work / f"{GATE_GROUP}_catalog.json"
    triples = work / f"{GATE_GROUP}_triples.json"
    if not triples.exists():
        subprocess.run(
            [
                sys.executable,
                "benchmarks/open_one_rec/tools/convert_catalog.py",
                "--dataset-path",
                str(dataset),
                "--mapping-file",
                f"{GATE_GROUP}.json",
                "--output-path",
                str(catalog),
            ],
            cwd=REPO_ROOT,
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                "tools/constraints/build_constraint_triples.py",
                "--catalog",
                str(catalog),
                "--output",
                str(triples),
                "--begin",
                "<|sid_begin|>",
                "--end",
                "<|sid_end|>",
            ],
            cwd=REPO_ROOT,
            check=True,
        )
    return dataset, triples


def gate_settings() -> tuple[str, str, list[str]]:
    """Resolve the model revision, memory utilization and Prefill buckets as the gate."""
    revision = os.environ.get("V1_RECALL_MODEL_REVISION", DEFAULT_REVISION)
    memory = os.environ.get("V1_RECALL_GPU_MEMORY_UTILIZATION", "")
    buckets = os.environ.get("V1_RECALL_PREFILL_TOKEN_BUCKETS", "").split()
    return revision, memory, buckets


def benchmark_command(
    model_path: Path,
    revision: str,
    memory: str,
    buckets: list[str],
    dataset: Path,
    triples: Path,
    artifact: Path,
    result_dir: Path,
) -> list[str]:
    """The gate's sid2pid command, with the diagnostic launcher in place of -m."""
    platform_args: list[str] = []
    if memory:
        platform_args.extend(["--gpu-memory-utilization", memory])
    if buckets:
        platform_args.extend(["--prefill-token-buckets", *buckets])
    return [
        sys.executable,
        str(LAUNCHER),
        "--model",
        str(model_path),
        "--model-revision",
        revision,
        *platform_args,
        "--dataset-path",
        str(dataset),
        "--catalog-path",
        str(triples),
        "--constraint-artifact",
        str(artifact),
        "--task-types",
        *GATE_TASKS,
        "--num-prompts",
        "1000",
        "--batch-size",
        "4",
        "--n",
        "128",
        "--temperature",
        "0.6",
        "--result-dir",
        str(result_dir),
    ]


def gate_environment(mode: str, attempt_dir: Path) -> dict[str, str]:
    env = {
        **os.environ,
        "VLLM_GR_TARGET_DEVICE": "cuda",
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "V1_RECALL_DIAGNOSTICS": "1",
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "DIAG1136_OUT": str(attempt_dir),
        "DIAG1136_MODE": mode,
    }
    env.pop("VLLM_USE_V2_MODEL_RUNNER", None)
    env.pop("V1_RECALL_PREFIX_CALIBRATION_PATH", None)
    env.pop("DIAG1136_KV", None)
    env.pop("CUDA_LAUNCH_BLOCKING", None)
    if mode == "blocking":
        env["CUDA_LAUNCH_BLOCKING"] = "1"
    return env


def run_attempt(
    command: list[str], env: dict[str, str], log_path: Path, tag: str, timeout_s: float
) -> tuple[int | None, bool]:
    """Stream one attempt to its log file and the interesting lines to the console."""
    expired = threading.Event()
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(  # noqa: S603
            command,
            cwd=REPO_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            bufsize=1,
            start_new_session=True,
        )

        def expire() -> None:
            expired.set()
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

        timer = threading.Timer(timeout_s, expire)
        timer.start()
        printed = 0
        try:
            assert process.stdout is not None
            for line in process.stdout:
                log.write(line)
                clean = _ANSI.sub("", line).rstrip()
                if printed < 300 and _INTERESTING.search(clean):
                    print(f"[{tag}] {clean[:300]}", flush=True)
                    printed += 1
            code = process.wait()
        finally:
            timer.cancel()
            if process.poll() is None:
                expire()
                process.wait()
    return code, expired.is_set()


def classify(text: str, code: int | None, timed_out: bool) -> str:
    if timed_out:
        return "TIMEOUT"
    if _ILLEGAL.search(text):
        return "IMA"
    if _OUT_OF_MEMORY.search(text):
        return "OOM"
    if _ASSERT.search(text):
        return "ASSERT"
    if code == 0 and _STARTUP_OK.search(text):
        return "OK"
    return "OTHER"


def kv_for_attempt(number: int, shard: int) -> str:
    """Alternate the first arm of each pair, starting opposite ways across pods."""
    pair, offset = divmod(number - 1, 2)
    return ("fixed", "extensible")[(pair + offset + shard) % 2]


def capture_evidence(text: str, kv: str, bucket: int) -> dict[str, object]:
    """Require the expected path rather than treating process exit as coverage."""
    modes = re.findall(r"KV_CAPTURE requested=\w+ actual=(\w+)", text)
    marker = f"Capturing GR Prefill FULL graph: {bucket} tokens, 4 requests"
    starts = [m.start() for m in re.finditer(re.escape(marker), text)]
    profile = text.find("GR V2 graph memory (profile)")
    actual = text.find("GR V2 graph memory (actual)")
    allocation = text.find("GPU KV cache size:")
    target = text.rfind("Capturing GR Prefill FULL graph:")
    if kv == "fixed":
        reached = (
            modes == [kv, kv] and len(starts) == 2 and starts[0] < profile < allocation < starts[1]
        )
    else:
        reached = modes == [kv] and len(starts) == 1 and profile == -1
    done = (
        reached
        and starts[-1] < actual
        and (kv == "fixed" or actual < text.find("Extended KV cache to"))
        and f"FULL capture unsupported for {bucket} tokens" not in text
    )
    return {
        "kv": kv,
        "observed_kv": modes,
        "largest_full_count": len(starts),
        "profile_completed": profile >= 0,
        "target_reached": reached,
        "capture_verified": done,
        "target_ima": (
            reached
            and starts[-1] == target
            and actual == -1
            and bool(_ILLEGAL.search(text[starts[-1] :]))
            and "gpu_prefill_graph_runner_v2.py" in text
            and "cuCtxSynchronize" in text
        ),
    }


def timeline(lines: list[str], largest_bucket: int, pass_number: int = 2) -> dict[str, object]:
    """Host-side timings of the real capture pass's largest Prefill FULL step."""
    info: dict[str, object] = {}
    marker = f"Capturing GR Prefill FULL graph: {largest_bucket} tokens"
    starts = [index for index, line in enumerate(lines) if marker in line]
    if len(starts) >= pass_number:
        start = starts[pass_number - 1]
        begin = _seconds(lines[start])
        rest = lines[start + 1 :]
        error = next((i for i, line in enumerate(rest) if "Traceback" in line), None)
        # A raw log has no timestamp on the traceback; the launcher's own line
        # follows it within milliseconds.
        failed = next((i for i, line in enumerate(rest) if " STARTUP_FAILED " in line), None)
        done = next(
            (i for i, line in enumerate(rest) if "Capturing GR Prefill FULL graph:" in line),
            None,
        )
        error_time = None
        for index in (error, failed):
            if index is not None and _seconds(rest[index]) is not None:
                error_time = _seconds(rest[index])
                break
        if begin is not None and error_time is not None:
            info["full_step_to_traceback_s"] = round(error_time - begin, 3)
        elif begin is not None and done is not None and _seconds(rest[done]) is not None:
            info["full_step_s"] = round(_seconds(rest[done]) - begin, 3)

    diag = [line for line in lines if _DIAG_LINE.search(line)]

    def message(line: str) -> str:
        found = _DIAG_LINE.search(line)
        return found.group(1) if found else ""

    begin_at = None
    for index, line in enumerate(diag):
        if message(line).startswith(
            f"FULL_WARMUP_BEGIN pass={pass_number} tokens={largest_bucket} "
        ):
            begin_at = index
    if begin_at is None or _seconds(diag[begin_at]) is None:
        return info
    step = diag[begin_at:]
    for index, line in enumerate(step[1:], 1):
        if message(line).startswith("FULL_WARMUP_BEGIN"):
            step = step[:index]
            break
    begin_s = _seconds(diag[begin_at])

    def first_index(prefix: str) -> int | None:
        for index, line in enumerate(step):
            if message(line).startswith(prefix):
                return index
        return None

    end_at = first_index("FULL_WARMUP_END")
    if end_at is not None:
        info["warmup_host_launch_s"] = round(_seconds(step[end_at]) - begin_s, 3)
        info["warmup_layers"] = message(step[end_at]).split("layers=")[-1]
    ready_at = first_index("FULL_INPUTS_READY")
    sync_at = first_index("FULL_GRAPH_ENTER_SYNC_BEGIN")
    fail_at = first_index("FULL_GRAPH_ENTER_SYNC_FAIL")
    ok_at = first_index("FULL_GRAPH_ENTER_SYNC_OK")
    if ready_at is not None and sync_at is not None:
        info["inputs_ready_to_sync_begin_s"] = round(
            _seconds(step[sync_at]) - _seconds(step[ready_at]), 3
        )
    if sync_at is not None and fail_at is not None:
        info["sync_begin_to_fail_s"] = round(_seconds(step[fail_at]) - _seconds(step[sync_at]), 3)
    elif sync_at is not None and ok_at is not None:
        info["sync_begin_to_ok_s"] = round(_seconds(step[ok_at]) - _seconds(step[sync_at]), 3)
    begins = [line for line in step if message(line).startswith("LAYER_SYNC_BEGIN ")]
    oks = [line for line in step if message(line).startswith("LAYER_SYNC_OK ")]
    fails = [line for line in step if message(line).startswith("LAYER_SYNC_FAIL ")]
    info["layer_sync_ok"] = len(oks)
    if len(oks) < len(begins):
        info["last_layer_sync_begin"] = message(begins[-1])
    if fails:
        info["last_layer_sync_fail"] = message(fails[-1])
    return info


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--output-dir", default="diag1136", help="artifacts, relative to the repository root"
    )
    parser.add_argument("--work-dir", help="inputs and scratch; default: a temp directory")
    parser.add_argument("--modes", default="plain", help="comma-separated subset of the modes")
    parser.add_argument("--attempts", type=int, default=60, help="maximum number of attempts")
    parser.add_argument(
        "--compare-kv",
        action="store_true",
        help="pair fixed and extensible KV cold starts on one L4, with graph estimation enabled",
    )
    parser.add_argument(
        "--budget-minutes", type=float, default=120.0, help="do not start attempts past this"
    )
    parser.add_argument("--attempt-timeout-minutes", type=float, default=25.0)
    parser.add_argument(
        "--cold-first",
        type=int,
        default=0,
        help="use new temporary compile caches for the first N attempts",
    )
    parser.add_argument(
        "--sanitizer-attempts",
        type=int,
        default=0,
        help="run this many attempts right after the first one under compute-sanitizer",
    )
    parser.add_argument(
        "--sanitizer", help="compute-sanitizer binary; default: PATH or /usr/local/cuda*"
    )
    parser.add_argument("--sanitizer-timeout-minutes", type=float, default=30.0)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    modes = [mode for mode in args.modes.split(",") if mode]
    if not modes or any(mode not in MODES for mode in modes):
        _log(f"invalid --modes {args.modes!r}; choose from {', '.join(MODES)}")
        return 2
    shard = int(os.environ.get("BUILDKITE_PARALLEL_JOB") or "0")
    out_dir = Path(args.output_dir).resolve()
    if args.compare_kv:
        if args.attempts < 2 or args.attempts % 2 or args.sanitizer_attempts or modes != ["plain"]:
            _log(
                "--compare-kv requires an even positive attempt count, plain mode and no sanitizer"
            )
            return 2
        out_dir = out_dir / f"shard-{shard}"
        args.cold_first = args.attempts
    logs_dir = out_dir / "attempts"
    if logs_dir.exists():
        _log(f"Refusing to mix previous attempt logs in {logs_dir}")
        return 2
    logs_dir.mkdir(parents=True)
    work_dir = Path(args.work_dir) if args.work_dir else Path(tempfile.mkdtemp(prefix="diag1136-"))
    inputs_dir = work_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    revision, memory, buckets = gate_settings()
    if args.compare_kv and (memory != "0.7" or buckets != ["12288", "16384", "22808"]):
        _log("KV comparison requires the L4 Ready memory budget and buckets")
        return 2
    largest_bucket = max((int(bucket) for bucket in buckets), default=0)
    sanitizer = find_sanitizer(args.sanitizer)
    # The first attempt stays plain; the sanitized ones follow it.
    sanitizer_total = min(max(args.sanitizer_attempts, 0), args.attempts - 1) if sanitizer else 0
    if args.sanitizer_attempts and not sanitizer:
        _log("SANITIZER_UNAVAILABLE compute-sanitizer was not found; the attempts run without it")

    snapshot_environment(out_dir)
    if not memory or not buckets:
        _log(
            "GATE SETTINGS MISSING: set V1_RECALL_GPU_MEMORY_UTILIZATION and "
            "V1_RECALL_PREFILL_TOKEN_BUCKETS to the Decode benchmark step's values"
        )
    _log(
        f"LOOP_BEGIN modes={','.join(modes)} attempts<={args.attempts} "
        f"budget_min={args.budget_minutes} cold_first={args.cold_first} "
        f"sanitizer={sanitizer or 'none'} sanitizer_attempts={sanitizer_total} "
        f"memory={memory!r} buckets={buckets}"
    )

    if Path(args.model).is_dir():
        model_path = Path(args.model)
    else:
        from huggingface_hub import snapshot_download

        model_path = Path(snapshot_download(repo_id=args.model, revision=revision))
    dataset, triples = prepare_inputs(inputs_dir)
    artifact = inputs_dir / f"{GATE_GROUP}.safetensors"
    _log(
        f"INPUTS_READY model={model_path} triples={triples} prep_s={time.monotonic() - started:.0f}"
    )

    records: list[dict[str, object]] = []
    for number in range(1, args.attempts + 1):
        elapsed = time.monotonic() - started
        if number > 1 and elapsed > args.budget_minutes * 60:
            break
        sanitized = 1 < number <= 1 + sanitizer_total
        # Sanitized attempts do not take a place in the mode rotation.
        before = min(max(number - 2, 0), sanitizer_total)
        tool = ""
        if sanitized:
            tool = SANITIZER_TOOLS[(number - 2) % len(SANITIZER_TOOLS)]
            mode = tool
        else:
            mode = modes[(number - 1 - before) % len(modes)]
        kv = kv_for_attempt(number, shard) if args.compare_kv else "auto"
        tag = f"{number:02d}-{kv}-{mode}" if args.compare_kv else f"{number:02d}-{mode}"
        attempt_dir = logs_dir / tag
        attempt_dir.mkdir()
        cold = not sanitized and 0 < number - before <= args.cold_first
        command = benchmark_command(
            model_path,
            revision,
            memory,
            buckets,
            dataset,
            triples,
            artifact,
            work_dir / "scratch" / tag,
        )
        env = gate_environment("plain" if sanitized else mode, attempt_dir)
        if args.compare_kv:
            env["DIAG1136_KV"] = kv
            env["VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS"] = "1"
        if sanitized:
            command = sanitizer_command(tool, sanitizer, command, attempt_dir)
        cpu_before = _cpu_stat()
        load_before = _loadavg()
        gpu_before = _gpu_sample()
        _log(
            f"ATTEMPT_BEGIN {tag} cold={cold} shard={shard} "
            f"elapsed_min={elapsed / 60:.1f} loadavg={load_before} gpu=[{gpu_before}]"
        )
        attempt_started = time.monotonic()
        minutes = args.sanitizer_timeout_minutes if sanitized else args.attempt_timeout_minutes
        with tempfile.TemporaryDirectory(dir=work_dir) as cache:
            if cold:
                env.update(cold_environment(Path(cache)))
            code, timed_out = run_attempt(command, env, attempt_dir / "run.log", tag, minutes * 60)
        text = _read(attempt_dir / "run.log")
        clean_lines = [_ANSI.sub("", line).rstrip() for line in text.splitlines()]
        # Under the sanitizer the launcher's exit status is the tool's; its own
        # line says whether the startup completed.
        app_code = 0 if sanitized and _STARTUP_OK.search(text) else code
        result = classify(text, app_code, timed_out)
        evidence = capture_evidence(text, kv, largest_bucket) if args.compare_kv else {}
        if args.compare_kv and result == "OK" and not evidence["capture_verified"]:
            result = "UNVERIFIED"
        report = sanitizer_report(tool, attempt_dir, out_dir) if sanitized else None
        if sanitized and result in ("OK", "SANITIZER", "OTHER"):
            if result == "OK" and report is not None and report["errors"]:
                result = "SANITIZER"
            elif result == "OTHER" and _SANITIZER_FATAL.search(text):
                sanitizer_total = 0
                _log(f"SANITIZER_BROKEN {tag}: the later attempts run without it")
        record: dict[str, object] = {
            "tag": tag,
            "attempt": number,
            "mode": mode,
            "cold": cold,
            "result": result,
            "exit": code,
            "timed_out": timed_out,
            "wall_s": round(time.monotonic() - attempt_started, 1),
            "loadavg": load_before,
            "gpu_before": gpu_before,
            "cpu": _cpu_delta(cpu_before, _cpu_stat()),
            **evidence,
            **timeline(clean_lines, largest_bucket, 1 if kv == "extensible" else 2),
        }
        if report is not None:
            record["sanitizer"] = report
        records.append(record)
        _log("ATTEMPT " + json.dumps(record, sort_keys=True))
        if result not in ("OK", "SANITIZER"):
            _log(f"ATTEMPT_TAIL_BEGIN {tag} result={result}")
            for line in clean_lines[-160:]:
                print(f"[{tag}] {line[:300]}", flush=True)
            _log(f"ATTEMPT_TAIL_END {tag}")
        if report is not None:
            _log(f"SANITIZER {tag} " + json.dumps(report, sort_keys=True))
            for log in (out_dir / name for name in report["logs"]):
                for line in sanitizer_excerpt(log):
                    print(f"[{tag}] sanitizer: {line[:300]}", flush=True)
        (out_dir / "summary.json").write_text(json.dumps(records, indent=1), encoding="utf-8")
        if (
            args.compare_kv
            and number == 2
            and all(r["result"] in ("OTHER", "UNVERIFIED", "TIMEOUT") for r in records)
        ):
            _log("Both arms failed setup or coverage checks. Stopping this shard.")
            break

    counts: dict[str, dict[str, int]] = {}
    for record in records:
        arm = str(record.get("kv", record["mode"]))
        per_mode = counts.setdefault(arm, {})
        per_mode[str(record["result"])] = per_mode.get(str(record["result"]), 0) + 1
    _log(
        f"LOOP_END attempts={len(records)} elapsed_min={(time.monotonic() - started) / 60:.1f} "
        f"counts={json.dumps(counts, sort_keys=True)}"
    )
    if args.compare_kv:
        return int(len(records) != args.attempts or any(r["result"] != "OK" for r in records))
    return 0 if records else 1


if __name__ == "__main__":
    raise SystemExit(main())
