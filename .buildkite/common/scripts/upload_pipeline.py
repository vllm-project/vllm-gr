# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Select and expand Buildkite steps before uploading pipelines."""

import argparse
import json
import os
import shlex
import subprocess
import sys
import urllib.request
from http.client import HTTPException
from pathlib import Path
from typing import Any

import yaml

HARDWARE_PATH = Path(__file__).resolve().parents[1] / "ci_mirror_hardwares.yml"
CI_STEPS_PATH = HARDWARE_PATH.parents[1] / "ci-steps.yml"
# Scheduled build-level HF_TOKEN values can override a pod env entry with the
# same name. Presets inject the Kubernetes secret under this alias. `$$` survives
# Buildkite upload interpolation so the job shell exports HF_TOKEN afterwards.
HF_TOKEN_ENV = "VLLM_CI_HF_TOKEN"
HF_TOKEN_EXPORT = (
    f'if [ -n "$${{{HF_TOKEN_ENV}:-}}" ]; then export HF_TOKEN="$${{{HF_TOKEN_ENV}}}"; fi'
)
PATCH_INVENTORY_PATHS = {
    b"docs/design/patch_inventory.yaml",
    b"docs/design/runtime_patch_inventory.md",
}


def is_documentation(path: bytes) -> bool:
    return (
        path not in PATCH_INVENTORY_PATHS
        and not path.startswith(b"docs/cli/patches/")
        and (path.startswith(b"docs/") or path.endswith(b".md") or path == b"mkdocs.yml")
        and b"\\" not in path
        and not any(byte < 32 or byte == 127 for byte in path)
    )


def _git(*args: str) -> bytes:
    return subprocess.run(["git", *args], check=True, capture_output=True, timeout=60).stdout


def _is_docs_only_main_merge() -> bool:
    env = os.environ
    if (
        env.get("BUILDKITE_BRANCH") != "main"
        or env.get("BUILDKITE_SOURCE") != "webhook"
        or env.get("BUILDKITE_GITHUB_EVENT") != "push"
        or env.get("BUILDKITE_TAG")
        or env.get("BUILDKITE_REBUILT_FROM_BUILD_ID")
        or env.get("NIGHTLY") == "1"
    ):
        return False

    try:
        head, parent = _git("rev-parse", "HEAD", "HEAD^1").decode("ascii").split()
        if head != env.get("BUILDKITE_COMMIT") or not _is_docs_only_diff(parent, head):
            return False

        # A push can contain earlier code commits. Only skip if GitHub confirms
        # that the local diff spans the entire main branch update for a PR merge.
        # This relies on main blocking non-fast-forward updates. Otherwise, a
        # force-push back to an earlier merge could match its old activity record
        # before GitHub reports the rewind.
        url = "https://api.github.com/repos/vllm-project/vllm-gr/activity?ref=refs%2Fheads%2Fmain"
        with urllib.request.urlopen(url, timeout=5) as response:
            events = json.load(response)
        if not isinstance(events, list):
            return False
        matches = [
            event
            for event in events
            if isinstance(event, dict)
            and event.get("ref") == "refs/heads/main"
            and event.get("after") == head
        ]
        return (
            len(matches) == 1
            and matches[0].get("activity_type") == "pr_merge"
            and matches[0].get("before") == parent
        )
    except (OSError, HTTPException, subprocess.SubprocessError, ValueError) as error:
        print(f"Cannot classify main merge, running normal CI: {error}", file=sys.stderr)
        return False


def is_docs_only_build() -> bool:
    pr = os.environ.get("BUILDKITE_PULL_REQUEST", "")
    if pr == "false":
        return _is_docs_only_main_merge()
    if not pr.isdigit():
        return False
    if os.environ.get("BUILDKITE_PULL_REQUEST_BASE_BRANCH") != "main":
        return False

    try:
        # Buildkite can check out GitHub's synthetic merge instead of the PR head.
        head = os.environ.get("BUILDKITE_PULL_REQUEST_HEAD_COMMIT") or "HEAD"
        if head != "HEAD" and (
            len(head) != 40 or any(c not in "0123456789abcdef" for c in head.lower())
        ):
            raise ValueError("invalid PR head SHA")
        if _git("rev-parse", "--is-shallow-repository").strip() != b"false":
            raise ValueError("shallow checkout")
        _git("fetch", "--no-tags", "origin", "refs/heads/main")
        bases = _git("merge-base", "--all", "FETCH_HEAD", head).split()
        if len(bases) != 1:
            raise ValueError("no unique PR merge base")
        return _is_docs_only_diff(bases[0].decode("ascii"), head)
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        print(f"Cannot classify PR diff, running normal CI: {error}", file=sys.stderr)
        return False


def _is_docs_only_diff(base: str, head: str) -> bool:
    diff = _git(
        "diff", "--no-renames", "--ignore-submodules=none", "--name-status", "-z", base, head, "--"
    )
    # With rename detection disabled, a move must qualify at both paths.
    if not diff.endswith(b"\0"):
        return False
    fields = diff[:-1].split(b"\0")
    return len(fields) % 2 == 0 and all(
        status in {b"A", b"D", b"M"} and is_documentation(path)
        for status, path in zip(fields[::2], fields[1::2])
    )


def _preset_uses_scoped_hf_token(preset: dict[str, Any]) -> bool:
    plugins = preset.get("plugins")
    if not isinstance(plugins, list):
        return False
    for plugin in plugins:
        if not isinstance(plugin, dict):
            continue
        kubernetes = plugin.get("kubernetes")
        if not isinstance(kubernetes, dict):
            continue
        pod = kubernetes.get("podSpec")
        if not isinstance(pod, dict):
            continue
        containers = pod.get("containers")
        if not isinstance(containers, list):
            continue
        for container in containers:
            if not isinstance(container, dict):
                continue
            env = container.get("env")
            if not isinstance(env, list):
                continue
            for item in env:
                if not isinstance(item, dict) or item.get("name") != HF_TOKEN_ENV:
                    continue
                value_from = item.get("valueFrom")
                if not isinstance(value_from, dict):
                    continue
                secret = value_from.get("secretKeyRef")
                if (
                    isinstance(secret, dict)
                    and secret.get("name") == "hf-readonly-token"
                    and secret.get("key") == "token"
                ):
                    return True
    return False


def _prepend_hf_token_export(step: dict[str, Any]) -> None:
    """Restore HF_TOKEN from the scoped secret after Buildkite merges env."""
    export = HF_TOKEN_EXPORT

    def _join(command: str) -> str:
        if not command:
            return export
        if command.startswith(export):
            return command
        return f"{export}\n{command}"

    if "commands" in step:
        commands = step["commands"]
        if isinstance(commands, str):
            step["commands"] = _join(commands)
            return
        if isinstance(commands, list):
            if not commands or commands[0] != export:
                step["commands"] = [export, *commands]
            return
        raise ValueError("step commands must be a string or list when restoring HF_TOKEN")

    command = step.get("command")
    if command is None:
        return
    if isinstance(command, str):
        step["command"] = _join(command)
        return
    if isinstance(command, list):
        if not command or command[0] != export:
            step["command"] = [export, *command]
        return
    raise ValueError("step command must be a string or list when restoring HF_TOKEN")


def _monitor_cpu(step: dict[str, Any]) -> None:
    """Wrap command containers without replacing existing artifact patterns."""
    field = "commands" if "commands" in step else "command"
    command = step.get(field)
    if command is None:
        return
    if isinstance(command, list):
        command = "\n".join(command)
    if not isinstance(command, str):
        raise TypeError("CPU monitored commands must be strings or lists")
    step[field] = (
        "/opt/vllm-gr-cpu-monitor/bin/python -I "
        ".buildkite/common/scripts/monitor_cpu.py --shell " + shlex.quote(command)
    )
    paths = step.get("artifact_paths")
    if paths is None:
        paths = []
    if isinstance(paths, str):
        paths = [paths]
    if not isinstance(paths, list) or not all(isinstance(path, str) for path in paths):
        raise TypeError("artifact_paths must be a string, list of strings, or null")
    step["artifact_paths"] = [
        *paths,
        *(f"cpu-metrics/*/{name}" for name in ("cpu.png", "cpu.csv", "summary.json")),
    ]


def _diagnose_command(step: dict[str, Any]) -> None:
    field = "commands" if "commands" in step else "command"
    command = step.get(field)
    if command is None:
        return
    if isinstance(command, list):
        command = "\n".join(command)
    step[field] = "python3 tools/ci/job_diagnostics.py --shell " + shlex.quote(command)


def expand_steps(steps: list[Any], presets: dict[str, dict[str, Any]]) -> None:
    for step in steps:
        if not isinstance(step, dict):
            continue
        if "group" in step:
            expand_steps(step["steps"], presets)
        if "mirror_hardwares" not in step:
            continue
        name = step.pop("mirror_hardwares")
        if not isinstance(name, str) or name not in presets:
            raise ValueError(f"Unknown mirror_hardwares preset: {name!r}")
        preset = presets[name]
        conflicts = step.keys() & preset.keys()
        if conflicts:
            raise ValueError(f"Preset {name!r} conflicts with step fields: {sorted(conflicts)}")
        step.update(preset)
        _monitor_cpu(step)
        _diagnose_command(step)
        if _preset_uses_scoped_hf_token(preset):
            _prepend_hf_token_export(step)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pipeline", type=Path)
    parser.add_argument("--upload", action="store_true", help="Upload instead of printing YAML")
    args = parser.parse_args()

    if args.upload and args.pipeline.resolve() == CI_STEPS_PATH and is_docs_only_build():
        print("Skipping Buildkite CI steps for documentation-only changes.", file=sys.stderr)
        return 0

    try:
        presets = yaml.safe_load(HARDWARE_PATH.read_text(encoding="utf-8"))["mirror_hardwares"]
        pipeline = yaml.safe_load(args.pipeline.read_text(encoding="utf-8"))
        expand_steps(pipeline["steps"], presets)
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))

    rendered = yaml.safe_dump(pipeline, sort_keys=False)
    if args.upload:
        return subprocess.run(
            ["buildkite-agent", "pipeline", "upload"],
            input=rendered,
            text=True,
            check=False,
        ).returncode
    sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
