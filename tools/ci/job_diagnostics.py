# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Preserve per-attempt diagnostics and summarize retries without changing gates."""

import argparse
import json
import os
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


def category(status, text):
    if status == 0:
        return "passed"
    text = text.lower()
    if "out of memory" in text or "outofmemoryerror" in text:
        return "oom evidence"
    if "timeout" in text or "timed out" in text:
        return "timeout evidence"
    if "recall gate failed" in text:
        return "recall gate"
    if "assertionerror" in text or "assert " in text:
        return "assertion evidence"
    return "command failure; inspect log"


def run_command(command):
    job = os.environ["BUILDKITE_JOB_ID"]
    directory = Path("ci-diagnostics") / job
    directory.mkdir(parents=True, exist_ok=True)
    metadata = {
        "job": job,
        "step": os.environ.get("BUILDKITE_STEP_KEY", job),
        "retry": int(os.environ.get("BUILDKITE_RETRY_COUNT", "0")),
        "commit": os.environ.get("BUILDKITE_COMMIT"),
        "url": os.environ.get("BUILDKITE_BUILD_URL", "") + "#" + job,
    }
    # Separate immutable start/finish files avoid duplicate artifact paths.
    (directory / "started.json").write_text(json.dumps(metadata), encoding="utf-8")
    agent("artifact", "upload", str(directory / "started.json"))
    log_path = directory / "command.log"
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            ["bash", "-e", "-o", "pipefail", "-c", command],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        status = process.wait()
    status = status if status >= 0 else 128 - status
    metadata.update(
        exit_status=status, category=category(status, log_path.read_text(encoding="utf-8"))
    )
    (directory / "finished.json").write_text(json.dumps(metadata), encoding="utf-8")
    agent("artifact", "upload", str(directory / "finished.json"))
    agent("artifact", "upload", str(log_path))
    return status


def summarize(directory):
    groups = defaultdict(list)
    for start in directory.glob("*/started.json"):
        data = json.loads(start.read_text(encoding="utf-8"))
        finish = start.with_name("finished.json")
        if finish.exists():
            data = json.loads(finish.read_text(encoding="utf-8"))
        else:
            data["category"] = (
                "incomplete attempt; inspect Buildkite agent/timeout/cancellation reason"
            )
        groups[data["step"]].append(data)
    lines = [
        "### CI attempts and retry outcomes",
        "",
        "Categories describe log evidence, not a root-cause diagnosis.",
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
