# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Replay one reviewed CI failure locally. Never fetch logs or publish to GitHub."""

import argparse
import json
from pathlib import Path
from typing import Any

import regex as re

# Mask only recognized CI terms during screening. Keep the original text for
# exact workload matching and drafts, and check the rest of each field for leaks.
_CI_TERMS = re.compile(
    # RecommendationEvaluator.required_metrics uses configurable SID and PID cutoffs.
    r"(?i)(?<![\w.+-])(?:pid_)?(?:recall|(?:position1_)?pass)@[1-9][0-9]*(?![\w+-]|\.\w)|"
    # Only recognize public routes with their expected method or CLI option.
    r"(?-i:(?:^|\s)GET\s+/(?:health|v1/models))(?=\s|$)|"
    r"""(?-i:(?:^|[\s"'])(?:POST\s+|--endpoint(?:=|\s+))["']?/v1/completions["']?)(?=\s|$)|"""
    r"(?<![\w-])(?:hf_hub_download|HF_HUB_OFFLINE|HF_HUB_CACHE|hf_text_config|HF_ENDPOINT)(?![\w-])|"
    r"(?<=_)hf_token(?=_)|"
    r"\b(?:"
    r"""(?-i:prompt_token["']?\s*[:=]\s*["']<\|sid_begin\|>["'])|"""
    r"""(?:begin|end)_token["']?\s*[:=]\s*["']<\|sid_(?:begin|end)\|>["']|"""
    r"""include_stop_token["']?\s*[:=]\s*(?:True|False)|"""
    r"""(?:token|(?:eos|bos|pad|max|min)_token["']?)\s*[:=]\s*\d+"""
    r")(?=$|[\s,;)\]}]|\.(?=\s|$))|"
    r"\b(?:CANN|driver)\s+\d+(?:\.\d+){3}\b"
)
_SENSITIVE = re.compile(
    r"""(?i)://|www\.|@|(?:^|[\s="'])(?:/(?=\S)|~[/\\]|[a-z]:[/\\]|\\\\)|"""
    r"\b(?:authorization|bearer|cookie|password|secret|api[-_]?key)\b|"
    r"""(?:token|password|secret|api[_-]?key)["']?\s*[:=]|"""
    r"(?:gh[pousr]_|github_pat_|hf_|\bsk-)[a-z0-9_-]{8,}|"
    r"-----BEGIN|\b(?:\d{1,3}\.){3}\d{1,3}\b"
)
# The label parser reports the Python type of any non-object JSON value.
# Mask these literals only for HTML screening, never for matching or rendering.
_SIGNATURE_LITERALS = re.compile(
    r"<class '(?:list|str|NoneType|int|float|bool)'>|<serve\|bench\|check-env>"
)
_HTML = re.compile(r"<(?!s_[abc]_[0-9]+>)[a-zA-Z/!]")
_JOB_FRAGMENT = r"#[a-zA-Z0-9-]+"
_JOB_URL = re.compile(
    r"https://buildkite\.com/vllm/vllm-gr(?:-(?:cuda|npu)-comment)?/builds/\d+" + _JOB_FRAGMENT
)
_SHA = re.compile(r"[a-f0-9]{7,40}")


def field(record: dict[str, Any], name: str) -> str:
    value = record.get(name)
    if not isinstance(value, str) or not value.strip() or not value.isprintable():
        raise ValueError(f"missing or invalid {name}")
    html_input = _SIGNATURE_LITERALS.sub("#", value) if name == "signature" else value
    if _SENSITIVE.search(_CI_TERMS.sub("#", value)) or "`" in value or _HTML.search(html_input):
        raise ValueError(f"review and sanitize {name}")
    return value.strip()


def workload(record: dict[str, Any]) -> tuple[str, ...]:
    return tuple(field(record, key) for key in ("test", "platform", "config"))


def signature(record: dict[str, Any]) -> str:
    # Ignore process addresses, but keep hexadecimal error codes and workload parameters.
    normalized: str = re.sub(r"\bat 0x[0-9a-fA-F]{8,}\b", "at ADDRESS", field(record, "signature"))
    return normalized


def report(case: dict[str, Any]) -> str:
    """Build a draft only for reviewed, reproducible failures with a completed search."""
    if case.get("kind") == "infrastructure":
        return "Triage only: check agent availability and job events in Buildkite."
    if case.get("kind") == "pr-local":
        return "Triage only: send the evidence to the PR author for review."
    if case.get("kind") != "regression":
        return "Triage only: attribution unconfirmed."
    attempt = case.get("attempt")
    if not isinstance(attempt, dict):
        return "Triage only: missing attempt."
    status = attempt.get("exit_status")
    if type(status) is not int or status <= 0:
        return "Triage only: no completed failed attempt."
    for name in ("commit", "url", "step"):
        value = attempt.get(name)
        if not isinstance(value, str) or not value.strip():
            return f"Triage only: missing attempt {name}."
    if case.get("reproduced") is not True:
        return "Triage only: reproduction unconfirmed."
    if not isinstance(case.get("issues"), list):
        return "Triage only: issue search incomplete."

    sha, url = attempt["commit"], attempt["url"]
    # job_diagnostics.run_command falls back to a fragment without a build
    # URL and to the job ID without a step key. Neither identifies the step.
    fragment_only = re.fullmatch(_JOB_FRAGMENT, url)
    if not _SHA.fullmatch(sha) or (not fragment_only and not _JOB_URL.fullmatch(url)):
        raise ValueError("invalid revision or job link")
    job_id = url.split("#")[1]
    if "job" in attempt and attempt["job"] != job_id:
        raise ValueError("diagnostic job and link disagree")
    if fragment_only:
        return "Triage only: missing build URL."
    step = field(attempt, "step")
    if step == job_id:
        return "Triage only: missing step key."
    key = workload(case)
    test, platform, config = key
    reason = signature(case)
    matches = set()
    recorded = False
    incomplete = False
    for issue in case["issues"]:
        if workload(issue) != key or signature(issue) != reason:
            continue
        if str(issue.get("state", "open")).lower() != "open":
            return "Triage only: check for recurrence of a closed issue."
        number = issue["number"]
        if type(number) is not int or number <= 0:
            raise ValueError("invalid issue number")
        matches.add(number)
        jobs = issue.get("jobs")
        if not isinstance(jobs, list) or not all(
            isinstance(job, str) and _JOB_URL.fullmatch(job) for job in jobs
        ):
            incomplete = True
        elif url in jobs:
            recorded = True
    if len(matches) > 1:
        return "Triage only: multiple matching issues."
    if incomplete:
        return "Triage only: incomplete issue job history."
    if recorded:
        return "Already recorded: no new evidence for this job."
    if matches:
        return f"""Comment draft for #{matches.pop()} - requires maintainer confirmation

Reproduced at {sha} in [this Buildkite job]({url}).

    Test: {test}
    Platform: {platform}
    Configuration: {config}
    Failure: {reason}
    Observed: {field(case, "observed")}"""

    # The caller supplies earlier runs newest first, excluding retries of this build.
    baseline = "unavailable"
    for run in case.get("history", []):
        if run["outcome"] == "passed" and workload(run) == key:
            if not _SHA.fullmatch(run["commit"]):
                raise ValueError("invalid baseline revision")
            baseline = run["commit"]
            break

    return f"""DRAFT - requires maintainer confirmation

[Bug]: {platform} CI failure in {test}

### Your current environment

    {field(case, "environment")}
    Platform: {platform}
    Model and configuration: {config}

### Describe the bug

- Failed revision: {sha}
- [Buildkite job]({url})
- Last comparable pass: {baseline}

### Failure evidence

    Step: {step}
    Test: {test}
    Failure: {reason}
    Expected: {field(case, "expected")}
    Observed: {field(case, "observed")}

### Reproduction

    {field(case, "reproduce")}"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, help="reviewed JSON from the GR CI inspection skill")
    parser.add_argument(
        "--attempt", type=Path, help="use a finished.json artifact instead of inline attempt data"
    )
    args = parser.parse_args()
    try:
        case = json.loads(args.case.read_text(encoding="utf-8"))
        if args.attempt:
            if "attempt" in case:
                parser.error("supply only one attempt source")
            case["attempt"] = json.loads(args.attempt.read_text(encoding="utf-8"))
        result = report(case)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        parser.error("Incomplete or unsafe case. Check the skill input fields and redact locally.")
    print(result)


if __name__ == "__main__":
    main()
