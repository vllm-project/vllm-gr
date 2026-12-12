# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Run a CI command while sampling its container's CPU accounting."""

import csv
import html
import json
import math
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

CSV_LOCK = threading.Lock()


class Accounting:
    """Locate the current process in either cgroup hierarchy."""

    def __init__(self, proc=Path("/proc")):
        memberships = {}
        for line in (proc / "self/cgroup").read_text().splitlines():
            _, controllers, path = line.split(":", 2)
            for controller in controllers.split(","):
                memberships[controller] = path
        self.paths = {}
        ranks = {}
        for line in (proc / "self/mountinfo").read_text().splitlines():
            left, right = line.split(" - ", 1)
            fields, fs = left.split(), right.split()
            if fs[0] not in ("cgroup", "cgroup2"):
                continue
            controllers = [""] if fs[0] == "cgroup2" else fs[2].split(",")
            for controller in controllers:
                if controller not in memberships:
                    continue
                root = Path(fields[3].replace("\\040", " "))
                member = Path(memberships[controller])
                # Private cgroup namespaces expose the container as '/'.
                if member == Path("/"):
                    relative = Path(".")
                else:
                    try:
                        relative = member.relative_to(root)
                    except ValueError:
                        continue
                candidate = Path(fields[4].replace("\\040", " ")) / relative
                required = {"": ("cpu.stat",), "cpuacct": ("cpuacct.usage", "cpuacct.stat")}.get(
                    controller, ()
                )
                if not all((candidate / name).is_file() for name in required):
                    continue
                # Prefer namespace roots over bind-mounted subgroups, independent of mount order.
                rank = (root != Path("/"), len(root.parts), str(candidate))
                if controller not in ranks or rank < ranks[controller]:
                    ranks[controller] = rank
                    self.paths[controller] = candidate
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


def summarize(output):
    """Write statistics without importing optional plotting dependencies."""
    with CSV_LOCK, (output / "cpu.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        return rows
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
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    return rows


def render(output):
    rows = summarize(output)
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


def publish(output, snapshot):
    """Publish a uniquely named snapshot and refresh the job's build annotation."""
    if not os.environ.get("BUILDKITE_JOB_ID"):
        return
    image = output / f"cpu-{snapshot}.png"
    try:
        image.write_bytes((output / "cpu.png").read_bytes())
        subprocess.run(
            ["buildkite-agent", "artifact", "upload", str(image)],
            check=True,
            timeout=20,
            capture_output=True,
            text=True,
        )
        label = html.escape(os.environ.get("BUILDKITE_LABEL") or os.environ["BUILDKITE_JOB_ID"])
        body = (
            f"<details><summary>CPU usage: {label}</summary>"
            f"\n\n![CPU](artifact://{image.as_posix()})\n\n</details>"
        )
        subprocess.run(
            [
                "buildkite-agent",
                "annotate",
                "--style",
                "info",
                "--context",
                "cpu-" + os.environ["BUILDKITE_JOB_ID"],
            ],
            capture_output=True,
            input=body,
            text=True,
            check=True,
            timeout=20,
        )
    except Exception as error:  # noqa: BLE001 - telemetry must not fail the job
        warn(error)
    finally:
        try:
            image.unlink(missing_ok=True)
        except OSError as error:
            warn(error)


def warn(error):
    if isinstance(error, (subprocess.CalledProcessError, subprocess.TimeoutExpired)):
        detail = error.stderr or error.stdout or ""
        if isinstance(detail, bytes):
            detail = detail.decode(errors="replace")
        error = f"{error}: {detail.strip()}"
    print(f"CPU monitoring: {error}", file=sys.stderr, flush=True)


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
    output = Path("cpu-metrics") / (os.environ.get("BUILDKITE_JOB_ID") or "local")
    stopped = threading.Event()
    accounting = None
    try:
        output.mkdir(parents=True, exist_ok=True)
        accounting = Accounting()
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
                    with CSV_LOCK:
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

    def snapshots():
        start = time.monotonic()
        while not stopped.wait(60):
            try:
                if render(output):
                    publish(output, int(time.monotonic() - start))
            except Exception as error:  # noqa: BLE001 - telemetry must not fail the job
                warn(error)

    publisher = threading.Thread(target=snapshots, daemon=True) if accounting else None
    if publisher:
        publisher.start()
    thread = threading.Thread(target=sample, daemon=True) if accounting is not None else None
    if thread:
        thread.start()
    child = None
    pending = []

    def forward(signum, _frame):
        if child is None:
            pending.append(signum)
            return
        try:
            os.killpg(child.pid, signum)
        except ProcessLookupError:
            pass

    handlers = {signum: signal.getsignal(signum) for signum in (signal.SIGTERM, signal.SIGINT)}
    for signum in handlers:
        signal.signal(signum, forward)
    try:
        child = subprocess.Popen(command, start_new_session=True)
        for signum in pending:
            forward(signum, None)
        result = child.wait()
    finally:
        for signum, handler in handlers.items():
            signal.signal(signum, handler)
        stopped.set()
        if thread:
            thread.join(timeout=5)
            if publisher:
                publisher.join(timeout=50)
            try:
                if publisher and publisher.is_alive():
                    warn(
                        "Snapshot publisher still running; skipping final render to avoid concurrent writes"
                    )
                elif render(output):
                    publish(output, "final")
            except Exception as error:  # noqa: BLE001 - telemetry must not fail the job
                warn(error)
    return result if result >= 0 else 128 - result


if __name__ == "__main__":
    sys.exit(main())
