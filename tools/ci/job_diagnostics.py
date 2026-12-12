# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Preserve per-attempt diagnostics and summarize retries without changing gates."""

import argparse
import json
import os
import signal
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


def agent(*args):
    try:
        return subprocess.run(["buildkite-agent", *args], check=False).returncode
    except OSError as error:
        print(f"Diagnostic operation unavailable: {error}", file=sys.stderr)
        return 1


def write_record(path, metadata):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(metadata), encoding="utf-8")
    except OSError as error:
        print(f"Diagnostic record unavailable: {error}", file=sys.stderr)
        return
    agent("artifact", "upload", str(path))


def run_command(command):
    job = os.environ["BUILDKITE_JOB_ID"]
    directory = Path("ci-diagnostics") / job
    metadata = {
        "job": job,
        "step": os.environ.get("BUILDKITE_STEP_KEY", job),
        "retry": int(os.environ.get("BUILDKITE_RETRY_COUNT", "0")),
        "commit": os.environ.get("BUILDKITE_COMMIT"),
        "url": os.environ.get("BUILDKITE_BUILD_URL", "") + "#" + job,
    }
    # Never persist command output: Buildkite redacts its job log, not artifacts.
    write_record(directory / "started.json", metadata)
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

    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    for sig in handlers:
        signal.signal(sig, forward)
    try:
        child = subprocess.Popen(
            ["bash", "-e", "-o", "pipefail", "-c", command],
            start_new_session=True,
        )
        for sig in pending:
            forward(sig, None)
        status = child.wait()
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    status = status if status >= 0 else 128 - status
    metadata.update(
        exit_status=status,
        category="passed" if status == 0 else "command failure; inspect Buildkite job log",
    )
    write_record(directory / "finished.json", metadata)
    return status


def summarize(directory):
    groups = defaultdict(list)
    attempts = {
        p.parent for name in ("started.json", "finished.json") for p in directory.glob(f"*/{name}")
    }
    for attempt in sorted(attempts):
        finish = attempt / "finished.json"
        if finish.exists():
            data = json.loads(finish.read_text(encoding="utf-8"))
        else:
            data = json.loads((attempt / "started.json").read_text(encoding="utf-8"))
            data["category"] = (
                "incomplete attempt; inspect Buildkite agent/timeout/cancellation reason"
            )
        groups[data["step"]].append(data)
    lines = [
        "### CI attempts and retry outcomes",
        "",
        "Use the redacted Buildkite job log to investigate command failures.",
        "",
    ]
    for step, attempts in sorted(groups.items()):
        attempts.sort(key=lambda item: item["retry"])
        first = next((a for a in attempts if a["category"] != "passed"), None)
        if first:
            lines.append(
                f"- `{step}`: first failure [{first['category']}]({first['url']}); latest attempt {attempts[-1]['retry']}: {attempts[-1]['category']}."
            )
    if not groups:
        lines.append(
            "No diagnostic artifacts were collected. Check image/agent setup and artifact download logs; this is not a passing test result."
        )
    elif not any(a["category"] != "passed" for attempts in groups.values() for a in attempts):
        lines.append("All recorded command attempts passed.")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shell")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.summary:
        download = agent("artifact", "download", "ci-diagnostics/*", ".", "--include-retried-jobs")
        report = summarize(Path("ci-diagnostics"))
        if download:
            report += "\nArtifact download failed or was incomplete; inspect the summary job log.\n"
        Path("ci-attempts.md").write_text(report, encoding="utf-8")
        print(report)
        agent("artifact", "upload", "ci-attempts.md")
        agent("annotate", report, "--style", "info", "--context", "ci-attempts")
        return 0
    if args.shell is None:
        parser.error("provide --shell or --summary")
    return run_command(args.shell)


if __name__ == "__main__":
    sys.exit(main())
