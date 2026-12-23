# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Run a CI command while sampling its container CPU and RAM accounting."""

import csv
import html
import json
import math
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

CSV_LOCKS = {name: threading.Lock() for name in ("cpu.csv", "memory.csv")}
# upload_pipeline.py checks for this exact line: monitors that define it upload
# their own invocation-scoped results, so the pipeline skips its fallback for
# older monitors' fixed-name files.
INVOCATION_SCOPED_UPLOADS = True


def unescape_mount(value):
    for encoded, decoded in [(r"\040", " "), (r"\011", "\t"), (r"\012", "\n"), (r"\134", "\\")]:
        value = value.replace(encoded, decoded)
    return value


def cgroup_paths(proc, required):
    """Resolve controller paths without requiring unrelated resource counters."""
    memberships = {}
    for line in (proc / "self/cgroup").read_text().splitlines():
        _, controllers, path = line.split(":", 2)
        for controller in controllers.split(","):
            memberships[controller] = path
    paths = {}
    ranks = {}
    for line in (proc / "self/mountinfo").read_text().splitlines():
        left, right = line.split(" - ", 1)
        fields, fs = left.split(), right.split()
        if fs[0] not in ("cgroup", "cgroup2"):
            continue
        controllers = [""] if fs[0] == "cgroup2" else fs[2].split(",")
        for controller in controllers:
            if controller not in memberships or controller not in required:
                continue
            root = Path(unescape_mount(fields[3]))
            member = Path(memberships[controller])
            # Private cgroup namespaces expose the container as '/'.  A mount
            # inherited from an outer namespace may report a root above that
            # point (for example '/..'), so only accept a mount rooted exactly
            # at the namespace root.  Otherwise its files can describe an
            # ancestor or sibling cgroup rather than this process's cgroup.
            if member == Path("/"):
                if root != Path("/"):
                    continue
                relative = Path(".")
            else:
                try:
                    relative = member.relative_to(root)
                except ValueError:
                    continue
            candidate = Path(unescape_mount(fields[4])) / relative
            if not all((candidate / name).is_file() for name in required[controller]):
                continue
            # Prefer namespace roots over bind-mounted subgroups, independent of mount order.
            rank = (root != Path("/"), len(root.parts), str(candidate))
            if controller not in ranks or rank < ranks[controller]:
                ranks[controller] = rank
                paths[controller] = candidate
    return paths


class Accounting:
    """Read CPU accounting independently of memory-controller availability."""

    def __init__(self, proc=Path("/proc")):
        self.paths = cgroup_paths(
            proc,
            {
                "": ("cpu.stat",),
                "cpuacct": ("cpuacct.usage", "cpuacct.stat"),
                "cpu": (),
            },
        )
        if "" not in self.paths and "cpuacct" not in self.paths:
            raise OSError("Current container CPU cgroup is not visible")

    def read(self):
        use_v2 = "" in self.paths
        if use_v2 and "cpuacct" in self.paths:
            try:
                use_v2 = "cpu" in (self.paths[""] / "cgroup.controllers").read_text().split()
            except OSError:
                use_v2 = False
        if use_v2:
            values = dict(
                line.split() for line in (self.paths[""] / "cpu.stat").read_text().splitlines()
            )
            if "usage_usec" in values:
                return tuple(
                    int(values.get(key, 0)) / 1e6
                    for key in ("usage_usec", "user_usec", "system_usec", "throttled_usec")
                )
            if "cpuacct" not in self.paths:
                raise OSError("Current cgroup has no CPU usage counter")
        cpuacct = self.paths["cpuacct"]
        usage = int((cpuacct / "cpuacct.usage").read_text()) / 1e9
        ticks = dict(line.split() for line in (cpuacct / "cpuacct.stat").read_text().splitlines())
        hz = os.sysconf("SC_CLK_TCK")
        cpu = self.paths.get("cpu")
        stats = (
            dict(line.split() for line in (cpu / "cpu.stat").read_text().splitlines())
            if cpu and (cpu / "cpu.stat").is_file()
            else {}
        )
        return (
            usage,
            int(ticks["user"]) / hz,
            int(ticks["system"]) / hz,
            int(stats.get("throttled_time", 0)) / 1e9,
        )


class MemoryAccounting:
    """Read RAM gauges and optional cumulative events; never reset kernel state."""

    def __init__(self, proc=Path("/proc")):
        paths = cgroup_paths(
            proc,
            {
                "": ("memory.current",),
                "memory": ("memory.usage_in_bytes",),
            },
        )
        use_v2 = "" in paths
        if use_v2 and "memory" in paths:
            try:
                use_v2 = "memory" in (paths[""] / "cgroup.controllers").read_text().split()
            except OSError:
                use_v2 = False
        self.version = 2 if use_v2 else 1
        self.path = paths.get("" if use_v2 else "memory")
        if self.path is None:
            raise OSError("Current container memory cgroup is not visible")
        self.reported = set()
        self.errors = []

    def optional(self, name, keyed=False, allow_max=False):
        try:
            raw = (self.path / name).read_text().strip()
            if keyed:
                values = dict(line.split() for line in raw.splitlines())
                return {key: self.number(value) for key, value in values.items()}
            return raw if allow_max and raw == "max" else self.number(raw)
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as error:
            message = f"{name}: {error}"
            self.errors.append(message)
            if name not in self.reported:
                warn(message)
                self.reported.add(name)
            return None

    @staticmethod
    def number(raw):
        value = int(raw)
        if value < 0:
            raise ValueError("negative memory counter")
        return value

    def read(self):
        self.errors = []
        usage_name = "memory.current" if self.version == 2 else "memory.usage_in_bytes"
        # Current usage is required; other fields may be unavailable on older kernels.
        usage = self.number((self.path / usage_name).read_text().strip())
        limit = self.optional(
            "memory.max" if self.version == 2 else "memory.limit_in_bytes",
            allow_max=self.version == 2,
        )
        unlimited = limit == "max"
        if self.version == 1 and limit is not None:
            page = os.sysconf("SC_PAGE_SIZE")
            unlimited = limit >= ((2**63 - 1) // page) * page
        peak = self.optional("memory.peak" if self.version == 2 else "memory.max_usage_in_bytes")
        events = self.optional("memory.events" if self.version == 2 else "memory.oom_control", True)
        events = events or {}
        hits = events.get("max") if self.version == 2 else self.optional("memory.failcnt")
        return {
            "usage_bytes": usage,
            "limit_bytes": None if unlimited else limit,
            "limit_state": "unlimited"
            if unlimited
            else "unavailable"
            if limit is None
            else "finite",
            "kernel_peak_bytes": peak,
            "oom_total": events.get("oom") if self.version == 2 else None,
            "oom_kill_total": events.get("oom_kill"),
            "oom_group_kill_total": events.get("oom_group_kill") if self.version == 2 else None,
            "limit_hits_total": hits,
            "cgroup_version": self.version,
            "cgroup_path": str(self.path),
            "error": "; ".join(self.errors),
        }


def csv_rows(output, name, timeout=None):
    path = output / name
    lock = CSV_LOCKS[name]
    if timeout is None:
        acquired = lock.acquire()
    else:
        acquired = lock.acquire(timeout=timeout)
    if not acquired:
        raise TimeoutError(f"Timed out waiting for {name}")
    try:
        if not path.is_file():
            return []
        with path.open(newline="") as stream:
            return list(csv.DictReader(stream))
    finally:
        lock.release()


def event_delta(rows, key):
    """Missing samples or a reset make job-window event attribution unavailable."""
    if not rows or any(row.get(key, "") == "" for row in rows):
        return None
    values = [int(row[key]) for row in rows]
    if any(new < old for old, new in zip(values, values[1:])):
        return None
    return values[-1] - values[0]


def memory_summary(rows):
    latest = rows[-1]
    observed = [int(row["usage_bytes"]) for row in rows if row.get("usage_bytes", "") != ""]
    return {
        "scope": "command container cgroup (RAM, excluding swap)",
        "cgroup_version": int(rows[0]["cgroup_version"]),
        "cgroup_path": rows[0]["cgroup_path"],
        "samples": len(rows),
        "duration_seconds": float(latest["elapsed_seconds"]),
        "last_usage_bytes": int(latest["usage_bytes"]) if latest["usage_bytes"] else None,
        "sampled_peak_bytes": max(observed) if observed else None,
        "kernel_peak_bytes": int(latest["kernel_peak_bytes"])
        if latest["kernel_peak_bytes"]
        else None,
        "kernel_peak_scope": "cgroup lifetime or external reset, not the job window",
        "limit_bytes": int(latest["limit_bytes"]) if latest["limit_bytes"] else None,
        "limit_state": latest["limit_state"],
        "events": {
            key: event_delta(rows, key + "_total")
            for key in ("oom", "oom_kill", "oom_group_kill", "limit_hits")
        },
        "errors": list(dict.fromkeys(row["error"] for row in rows if row.get("error"))),
    }


def collect_summary(output, final_memory=None, read_deadline=None):
    """Keep numeric CPU/RAM results even when plotting dependencies are absent."""

    def read_timeout():
        return None if read_deadline is None else max(0.0, read_deadline - time.monotonic())

    summary = {
        "job_id": os.environ.get("BUILDKITE_JOB_ID"),
        "commit": os.environ.get("BUILDKITE_COMMIT"),
        "scope": "command container cgroup",
    }
    rows, memory = [], []
    try:
        rows = csv_rows(output, "cpu.csv", timeout=read_timeout())
        if rows:
            complete = [row for row in rows if row["partial"] == "0"]
            partial = [row for row in rows if row["partial"] == "1"]
            durations = [float(row["interval_seconds"]) for row in rows]
            cores = sorted(float(row["cores"]) for row in complete)
            summary = {
                "job_id": os.environ.get("BUILDKITE_JOB_ID"),
                "commit": os.environ.get("BUILDKITE_COMMIT"),
                "scope": "command container cgroup",
                "duration_seconds": sum(durations),
                "average_cores": sum(
                    float(row["cores"]) * duration for row, duration in zip(rows, durations)
                )
                / sum(durations)
                if sum(durations) > 0
                else None,
                "complete_samples": len(complete),
                "partial_samples": len(partial),
                "peak_cores": max(cores) if cores else None,
                "p95_cores": cores[math.ceil(len(cores) * 0.95) - 1] if cores else None,
            }
    except Exception as error:  # noqa: BLE001 - RAM summaries remain independent
        rows = []
        warn(error)
    memory_read_error = None
    truncated = False
    try:
        memory = csv_rows(output, "memory.csv", timeout=read_timeout())
        valid = [
            row
            for row in memory
            if all(key is not None and value is not None for key, value in row.items())
        ]
        truncated = len(valid) != len(memory)
        memory = valid
        if memory:
            summary["memory"] = memory_summary(memory)
            if truncated:
                summary["memory"]["errors"].append("Incomplete memory CSV row")
                summary["memory"]["events"] = dict.fromkeys(summary["memory"]["events"])
    except Exception as error:  # noqa: BLE001 - CPU summaries remain independent
        memory = []
        memory_read_error = str(error)
        warn(error)
    try:
        if not memory and final_memory is not None and final_memory.get("latest") is not None:
            # No persisted samples survived; retain the actual observed gauges and source.
            summary["memory"] = memory_summary(
                [
                    {
                        key: "" if value is None else str(value)
                        for key, value in {
                            **final_memory["latest"],
                            "elapsed_seconds": final_memory["elapsed"],
                        }.items()
                    }
                ]
            )
            # A successful empty read is a confirmed zero.  A failed read could
            # not inspect the file, so the persisted row count is unknown.
            summary["memory"]["samples"] = None if memory_read_error else 0
            if memory_read_error:
                summary["memory"]["errors"].append(memory_read_error)
        if "memory" in summary and final_memory is not None:
            result = summary["memory"]
            result["window_complete"] = final_memory["complete"] and bool(memory) and not truncated
            result["errors"] = list(dict.fromkeys(result["errors"] + final_memory["errors"]))
            if not result["window_complete"]:
                result["events"] = dict.fromkeys(result["events"])
            peak = final_memory["peak"]
            if peak is not None:
                result["sampled_peak_bytes"] = max(result["sampled_peak_bytes"] or 0, peak)
    except Exception as error:  # noqa: BLE001 - CPU summaries remain independent
        memory = []
        warn(error)
    if not rows and not memory and "memory" not in summary:
        return rows, memory, summary
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return rows, memory, summary


def summarize(output):
    return collect_summary(output)[0]


def render(output, rows=None, summary=None):
    if rows is None:
        rows, _, summary = collect_summary(output)
    if not rows:
        return False
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 6))
    FigureCanvasAgg(fig)
    cpu, throttle = fig.subplots(2, 1, sharex=True)
    complete = [row for row in rows if row["partial"] == "0"]
    partial = [row for row in rows if row["partial"] == "1"]
    elapsed = [float(row["elapsed_seconds"]) for row in complete]
    for key, label in [("cores", "Total"), ("user_cores", "User"), ("system_cores", "System")]:
        cpu.plot(elapsed, [float(row[key]) for row in complete], label=label)
    if partial:
        cpu.scatter(
            [float(row["elapsed_seconds"]) for row in partial],
            [float(row["cores"]) for row in partial],
            marker="x",
            label="Partial final interval (total)",
        )
    cpu.set_ylabel("CPU cores used")
    cpu.legend()
    throttle.plot(
        [float(row["elapsed_seconds"]) for row in rows],
        [float(row["throttled_seconds"]) for row in rows],
    )
    throttle.set_ylabel("Throttled seconds / sample")
    throttle.set_xlabel("Seconds since command start")
    cpu.set_title(os.environ.get("BUILDKITE_LABEL") or "Container CPU usage")
    fig.tight_layout()
    fig.savefig(output / "cpu.png")
    return True


def render_memory(output, rows=None, summary=None):
    if rows is None:
        _, rows, combined = collect_summary(output)
        summary = combined.get("memory")
    if not rows:
        return False
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(12, 6))
    FigureCanvasAgg(fig)
    memory, events = fig.subplots(2, 1, sharex=True)
    elapsed = [float(row["elapsed_seconds"]) for row in rows]
    for key, label in [("usage_bytes", "RAM usage"), ("limit_bytes", "RAM limit")]:
        memory.plot(
            elapsed,
            [int(row[key]) / 1024**3 if row[key] else float("nan") for row in rows],
            label=label,
        )
    summary = summary if summary is not None else memory_summary(rows)
    peak = summary["sampled_peak_bytes"]
    if peak is not None:
        memory.axhline(peak / 1024**3, linestyle=":", label="Job sampled peak")
    memory.set_ylabel("GiB (excluding swap)")
    memory.legend()
    limit = summary["limit_bytes"]
    limit_label = f"{limit / 1024**3:.3f} GiB" if limit is not None else summary["limit_state"]
    memory.set_title(
        (os.environ.get("BUILDKITE_LABEL") or "Container RAM") + f"; limit: {limit_label}"
    )
    oom_keys = [
        ("oom", "OOM events"),
        ("oom_kill", "OOM-killed processes"),
        ("oom_group_kill", "Group OOM kills"),
    ]
    # Fixed, distinct styles: the twin axis would otherwise restart the color
    # cycle and draw limit hits like the first OOM counter.
    styles = {
        "oom": {"color": "tab:orange", "linestyle": "-"},
        "oom_kill": {"color": "tab:red", "linestyle": "-", "linewidth": 2},
        "oom_group_kill": {"color": "tab:purple", "linestyle": "-."},
        "limit_hits": {"color": "tab:gray", "linestyle": "--"},
    }
    oom_deltas = []
    for key, label in oom_keys:
        delta = summary["events"][key]
        if delta is not None:
            oom_deltas.append(delta)
            initial = int(rows[0][key + "_total"])
            events.step(
                elapsed,
                [int(row[key + "_total"]) - initial for row in rows],
                where="post",
                label=label,
                **styles[key],
            )
    hits = None
    limit_delta = summary["events"]["limit_hits"]
    if limit_delta is not None:
        # Limit hits can be orders of magnitude larger than OOM kills.  Keep
        # them on their own scale so an actual kill remains visible.
        hits = events.twinx()
        initial = int(rows[0]["limit_hits_total"])
        hits.step(
            elapsed,
            [int(row["limit_hits_total"]) - initial for row in rows],
            where="post",
            label="Limit hits (right axis)",
            **styles["limit_hits"],
        )
        hits.set_ylabel("Limit hits since command start")
        hits.set_ylim(bottom=0, top=max(1, limit_delta))
        hits.yaxis.set_major_locator(MaxNLocator(integer=True))
    if events.lines or hits is not None:
        # One combined legend, drawn on the top-most axis, so the right-axis
        # entry can neither cover nor be covered by the OOM entries.
        handles = [*events.lines, *(hits.lines if hits is not None else [])]
        (hits or events).legend(handles, [line.get_label() for line in handles], loc="upper left")
    if not events.lines and hits is None:
        events.text(
            0.5, 0.5, "Event counters unavailable or reset", ha="center", transform=events.transAxes
        )
    counts = " | ".join(
        f"{label}: {'unavailable' if summary['events'][key] is None else summary['events'][key]}"
        for key, label in [*oom_keys, ("limit_hits", "Limit hits")]
    )
    events.set_title(f"Window totals \u2014 {counts}", fontsize=10)
    events.set_ylabel("OOM events since command start")
    events.set_xlabel("Seconds since command start")
    events.set_ylim(bottom=0, top=max([1, *oom_deltas]))
    events.yaxis.set_major_locator(MaxNLocator(integer=True))
    historical = summary["kernel_peak_bytes"]
    fig.suptitle(
        "Cgroup historical peak: "
        + (
            f"{historical / 1024**3:.3f} GiB (not job-scoped)"
            if historical is not None
            else "unavailable"
        )
    )
    fig.tight_layout()
    fig.savefig(output / "memory.png")
    return True


def render_and_publish(output, snapshot, deadline=None, final_memory=None):
    now = time.monotonic()
    if deadline is None:
        deadline = now + 40
    # Never let a busy CSV lock consume the publication budget.  The metric
    # whose lock is unavailable is skipped for this cycle; the next refresh
    # reads it again.
    read_deadline = None if final_memory is not None else now + max(0.0, deadline - now) / 4
    try:
        rows, memory, summary = collect_summary(output, final_memory, read_deadline=read_deadline)
    except Exception as error:  # noqa: BLE001 - summary failures must preserve child status
        warn(error)
        return []
    generated = ["summary.json"] if rows or "memory" in summary else []
    for renderer, metric, captured, stats in [
        (render, "cpu", rows, summary),
        (render_memory, "memory", memory, summary.get("memory")),
    ]:
        try:
            if renderer(output, rows=captured, summary=stats):
                generated.append(metric + ".png")
                publish(output, snapshot, metric, deadline=deadline)
        except Exception as error:  # noqa: BLE001 - one metric must not disable the other
            warn(error)
    return generated


def refresh_snapshots(output, stopped):
    start = time.monotonic()
    deadline = start + 60
    while not stopped.wait(max(0, deadline - time.monotonic())):
        try:
            render_and_publish(output, int(time.monotonic() - start))
        except Exception as error:  # noqa: BLE001 - telemetry must not fail the job
            warn(error)
        deadline += 60
        now = time.monotonic()
        if deadline < now:
            deadline += math.ceil((now - deadline) / 60) * 60


def publish(output, snapshot, metric="cpu", deadline=None):
    """Publish a uniquely named snapshot and refresh the job's build annotation."""
    if not os.environ.get("BUILDKITE_JOB_ID"):
        return
    if deadline is None:
        deadline = time.monotonic() + 40

    def remaining():
        budget = deadline - time.monotonic()
        if budget <= 0:
            raise TimeoutError("Snapshot publication budget exhausted")
        return min(20, budget)

    image = output / f"{metric}-{snapshot}.png"
    try:
        image.write_bytes((output / f"{metric}.png").read_bytes())
        subprocess.run(
            ["buildkite-agent", "artifact", "upload", str(image)],
            check=True,
            timeout=remaining(),
            capture_output=True,
            text=True,
        )
        label = html.escape(os.environ.get("BUILDKITE_LABEL") or os.environ["BUILDKITE_JOB_ID"])
        title = "CPU usage" if metric == "cpu" else "RAM usage"
        body = (
            f"<details><summary>{title}: {label}</summary>"
            f"\n\n![{metric.upper()}](artifact://{image.as_posix()})\n\n</details>"
        )
        subprocess.run(
            [
                "buildkite-agent",
                "annotate",
                "--style",
                "info",
                "--context",
                metric + "-" + os.environ["BUILDKITE_JOB_ID"],
            ],
            capture_output=True,
            input=body,
            text=True,
            check=True,
            timeout=remaining(),
        )
    except Exception as error:  # noqa: BLE001 - telemetry must not fail the job
        warn(error)
    finally:
        try:
            image.unlink(missing_ok=True)
        except OSError as error:
            warn(error)


def upload_results(
    output, names=("cpu.csv", "memory.csv", "summary.json", "cpu.png", "memory.png")
):
    """Upload only known results from this invocation, without directory globbing."""
    if not os.environ.get("BUILDKITE_JOB_ID"):
        return
    deadline = time.monotonic() + 40
    for name in names:
        try:
            path = output / name
            if not path.is_file():
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                warn("Final artifact upload budget exhausted")
                break
            subprocess.run(
                ["buildkite-agent", "artifact", "upload", str(path)],
                check=True,
                capture_output=True,
                text=True,
                timeout=min(20, remaining),
            )
        except Exception as error:  # noqa: BLE001 - artifact failures must preserve child status
            warn(error)


def warn(error):
    if isinstance(error, (subprocess.CalledProcessError, subprocess.TimeoutExpired)):
        detail = error.stderr or error.stdout or ""
        if isinstance(detail, bytes):
            detail = detail.decode(errors="replace")
        error = f"{error}: {detail.strip()}"
    try:
        print(f"Resource monitoring: {error}", file=sys.stderr, flush=True)
    except Exception:
        # A closed stderr pipe must not turn a warning into a different exit
        # code.  Redirect the descriptor so Python's interpreter-shutdown
        # flush cannot fail again (which would report exit status 120).
        try:
            devnull = os.open(os.devnull, os.O_WRONLY)
            try:
                os.dup2(devnull, sys.stderr.fileno())
            finally:
                os.close(devnull)
            try:
                sys.stderr.flush()
            except Exception:
                pass
        except Exception:
            pass


def forward_to_child(child, signum):
    try:
        os.killpg(child.pid, signum)
    except ProcessLookupError:
        pass


def main():
    command = sys.argv[1:]
    if command[:1] == ["--shell"]:
        if len(command) != 2:
            raise SystemExit("Expected one shell command after --shell")
        shell = shlex.split(os.environ.get("BUILDKITE_SHELL") or "") or ["/bin/bash", "-e", "-c"]
        command = shell + [command[1]]
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        raise SystemExit("Expected a command after --")
    parent = Path("cpu-metrics") / (os.environ.get("BUILDKITE_JOB_ID") or "local")
    output = None
    try:
        parent.mkdir(parents=True, exist_ok=True)
        # Never inspect, delete or reuse earlier invocations' observations.
        output = Path(os.path.relpath(tempfile.mkdtemp(prefix="run-", dir=parent)))
    except OSError as error:
        warn(error)
    stopped = threading.Event()
    accounting = None
    try:
        output.mkdir(parents=True, exist_ok=True)
        accounting = Accounting()
    except Exception as error:  # noqa: BLE001 - telemetry must not fail the job
        warn(error)
        accounting = None

    memory = None
    try:
        output.mkdir(parents=True, exist_ok=True)
        memory = MemoryAccounting()
        initial_memory = memory.read()
        memory_start = time.monotonic()
        initial_timestamp = time.time()
    except Exception as error:  # noqa: BLE001 - CPU monitoring can still proceed
        warn(error)
        memory = None

    # Take the CPU baseline after RAM discovery/init so RAM setup delays do not
    # inflate the reported CPU duration or dilute average core usage.
    previous = None
    start = None
    if accounting is not None:
        try:
            previous = accounting.read()
            start = time.monotonic()
        except Exception as error:  # noqa: BLE001 - telemetry must not fail the job
            warn(error)
            accounting = None

    def sample():
        nonlocal previous
        try:
            last = start
            with (output / "cpu.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(
                    [
                        "timestamp",
                        "elapsed_seconds",
                        "interval_seconds",
                        "cores",
                        "user_cores",
                        "system_cores",
                        "throttled_seconds",
                        "partial",
                    ]
                )
                while True:
                    done = stopped.wait(1)
                    now = time.monotonic()
                    current = accounting.read()
                    interval = now - last
                    if interval <= 0:
                        if done:
                            break
                        continue
                    deltas = [max(0, new - old) for new, old in zip(current, previous)]
                    with CSV_LOCKS["cpu.csv"]:
                        writer.writerow(
                            [
                                time.time(),
                                now - start,
                                interval,
                                *(value / interval for value in deltas[:3]),
                                deltas[3],
                                int(done),
                            ]
                        )
                        stream.flush()
                    previous, last = current, now
                    if done:
                        break
        except Exception as error:  # noqa: BLE001 - telemetry must not fail the job
            warn(error)

    memory_state = {
        "complete": False,
        "errors": [],
        "peak": initial_memory["usage_bytes"] if memory is not None else None,
        "latest": dict(initial_memory) if memory is not None else None,
        "elapsed": 0,
    }

    def sample_memory():
        fields = ["timestamp", "elapsed_seconds", *initial_memory, "partial"]
        try:
            with (output / "memory.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)

                def write(values, elapsed, timestamp, partial):
                    with CSV_LOCKS["memory.csv"]:
                        writer.writerow(
                            {
                                "timestamp": timestamp,
                                "elapsed_seconds": elapsed,
                                **values,
                                "partial": int(partial),
                            }
                        )
                        stream.flush()

                with CSV_LOCKS["memory.csv"]:
                    writer.writeheader()
                memory_state["peak"] = initial_memory["usage_bytes"]
                write(initial_memory, 0, initial_timestamp, False)
                next_deadline = memory_start + 1
                while True:
                    done = stopped.wait(max(0.0, next_deadline - time.monotonic()))
                    timestamp = time.time()
                    elapsed = time.monotonic() - memory_start
                    try:
                        values = memory.read()
                        memory_state["latest"] = dict(values)
                        memory_state["elapsed"] = elapsed
                        memory_state["peak"] = max(memory_state["peak"], values["usage_bytes"])
                    except Exception as error:  # noqa: BLE001 - keep the command and CPU sampler alive
                        warn(error)
                        values = dict.fromkeys(initial_memory)
                        values.update(
                            cgroup_version=initial_memory["cgroup_version"],
                            cgroup_path=initial_memory["cgroup_path"],
                            limit_state="unavailable",
                            error=str(error),
                        )
                    write(values, elapsed, timestamp, done)
                    if done:
                        break
                    next_deadline += 1
                    after = time.monotonic()
                    if next_deadline <= after:
                        # Reads that overran several slots skip the missed
                        # deadlines instead of firing a burst of catch-up rows.
                        next_deadline = memory_start + int(after - memory_start) + 1
            memory_state["complete"] = True
        except Exception as error:  # noqa: BLE001 - telemetry must not fail the job
            memory_state["errors"].append(str(error))
            warn(error)

    def snapshots():
        refresh_snapshots(output, stopped)

    def start_worker(target, enabled, on_error=None):
        if not enabled:
            return None
        try:
            worker = threading.Thread(target=target, daemon=True)
            worker.start()
            return worker
        except Exception as error:  # noqa: BLE001 - telemetry must not prevent child startup
            if on_error is not None:
                on_error(str(error))
            warn(error)
            return None

    thread = None
    memory_thread = None
    publisher = None
    child = None
    pending = []

    def forward(signum, _frame):
        if child is None:
            pending.append(signum)
            return
        if getattr(child, "returncode", None) is not None:
            return
        forward_to_child(child, signum)

    handlers = {signum: signal.getsignal(signum) for signum in (signal.SIGTERM, signal.SIGINT)}
    for signum in handlers:
        signal.signal(signum, forward)
    try:
        if pending:
            warn(f"Signal {pending[0]} received before the command started; not launching it")
            return 128 + pending[0]
        try:
            child = subprocess.Popen(command, start_new_session=True)
            for signum in pending:
                forward_to_child(child, signum)
            # Threads consume task slots as well as descriptors.  Start the
            # monitoring workers only after the command exists; a worker that
            # cannot start is still non-fatal.
            thread = start_worker(sample, accounting is not None)
            memory_thread = start_worker(
                sample_memory, memory is not None, on_error=memory_state["errors"].append
            )
            publisher = start_worker(snapshots, thread is not None or memory_thread is not None)
            result = child.wait()
        finally:
            stopped.set()
            samplers = [worker for worker in (thread, memory_thread) if worker is not None]
            for worker in samplers:
                worker.join(timeout=5)
            if publisher:
                publisher.join(timeout=50)
            if (publisher and publisher.is_alive()) or any(
                worker.is_alive() for worker in samplers
            ):
                warn(
                    "Monitoring thread still running; skipping final render to avoid concurrent writes"
                )
                safe = []
                for worker, name in ((thread, "cpu.csv"), (memory_thread, "memory.csv")):
                    if worker is not None and not worker.is_alive():
                        safe.append(name)
                upload_results(output, names=safe)
            elif samplers or (output is not None and memory_state["latest"] is not None):
                generated = render_and_publish(output, "final", final_memory=memory_state)
                upload_results(output, names=["cpu.csv", "memory.csv", *(generated or [])])
    finally:
        for signum, handler in handlers.items():
            signal.signal(signum, handler)
    return result if result >= 0 else 128 - result


if __name__ == "__main__":
    sys.exit(main())
