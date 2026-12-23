# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Render one command and its image in a dedicated Buildkite comment pipeline."""

import json
import os
import runpy
import subprocess
from pathlib import Path

import yaml

DIRECTORY = Path(__file__).resolve().parents[2]
PIPELINES = {"vllm-gr-cuda-comment": "cuda", "vllm-gr-npu-comment": "npu"}


def request(event, env, checkout):
    """Require a Buildkite-trusted comment and a pipeline-configured maintainer ID."""
    device = PIPELINES.get(env.get("BUILDKITE_PIPELINE_SLUG"))
    issue = event["issue"]
    comment = event["comment"]
    actor = event["sender"]["id"]
    if (
        not device
        or env.get("BUILDKITE_SOURCE") != "webhook"
        or env.get("BUILDKITE_GITHUB_EVENT") != "issue_comment"
        or event["action"] != "created"
        or type(comment.get("id")) is not int
        or str(comment["id"]) != env.get("BUILDKITE_GITHUB_COMMENT_ID")
        or event["repository"]["full_name"] != "vllm-project/vllm-gr"
        or not isinstance(issue.get("pull_request"), dict)
        or issue["state"] != "open"
        or str(issue["number"]) != env.get("BUILDKITE_PULL_REQUEST")
        or env.get("BUILDKITE_PULL_REQUEST_BASE_BRANCH") != "main"
        or type(actor) is not int
        or type(comment["user"]["id"]) is not int
        or actor != comment["user"]["id"]
        or str(actor) not in env.get("GR_CI_MAINTAINER_IDS", "").split()
    ):
        raise ValueError("Expected an authorized PR comment on the selected pipeline")

    # GitHub issue_comment has no head SHA. Buildkite pins it when creating the build.
    if (
        len(checkout) != 40
        or any(c not in "0123456789abcdef" for c in checkout)
        or checkout != env.get("BUILDKITE_COMMIT")
        or env.get("BUILDKITE_PULL_REQUEST_HEAD_COMMIT", checkout) != checkout
    ):
        raise ValueError("Build must check out the triggering PR head")
    lines = comment["body"].strip().splitlines()
    words = lines[0].split() if len(lines) == 1 else []
    if len(words) != 2 or words[0] != f"/ci-{device}":
        raise ValueError(f"Expected /ci-{device} <job-key> on one line")
    return device, words[1]


def read(name):
    return yaml.safe_load((DIRECTORY / name).read_text(encoding="utf-8"))


def commands(steps):
    for step in steps:
        if "group" in step:
            # Never bypass an inherited condition or dependency by extracting a child.
            if step.keys() <= {"key", "group", "steps"}:
                yield from commands(step["steps"])
        elif "command" in step:
            yield step


def pipeline(device, key, commit):
    if device not in PIPELINES.values():
        raise ValueError("Unknown platform")
    bootstrap = read("ci-steps.yml")["steps"]
    image_key = f"{device}-image-build"
    (image,) = [step for step in bootstrap if step.get("key") == image_key]
    matches = []
    for tier in ("ready", "merge", "nightly"):
        name = f"test-{device}-{tier}.yml"
        for job in commands(read(name)["steps"]):
            if job.get("key") == key:
                matches.append((job, name))
    if len(matches) != 1:
        raise ValueError("Expected one exact command key on this platform")
    job, name = matches[0]
    # Only replace the normal image -> upload -> test dependency chain.
    (upload,) = [step for step in bootstrap if step.get("key") == job.get("depends_on")]
    if (
        upload.get("depends_on") != image_key
        or upload.get("command", "").split()[-1:] != [f".buildkite/{name}"]
        or any(field in job for field in ("if", "branches", "skip"))
        or not job.get("mirror_hardwares")
    ):
        raise ValueError("Job requires other steps or conditions")
    # The dedicated pipeline has already authorized this run independently of PR labels.
    image.pop("if", None)
    job["depends_on"] = image_key
    uploader = runpy.run_path(str(DIRECTORY / "common/scripts/upload_pipeline.py"))
    uploader["expand_steps"]([job], read("common/ci_mirror_hardwares.yml")["mirror_hardwares"])
    # Guard the final shell command before any checkout-provided wrappers run.
    for step in (image, job):
        step["command"] = f"git rev-parse HEAD | grep -Fxq {commit} || exit 1\n" + step["command"]
    return {"steps": [image, job]}


def main():
    event = json.loads(
        subprocess.check_output(["buildkite-agent", "meta-data", "get", "buildkite:webhook"])
    )
    checkout = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    device, key = request(event, os.environ, checkout)
    rendered = yaml.safe_dump(pipeline(device, key, checkout), sort_keys=False)
    subprocess.run(["buildkite-agent", "pipeline", "upload"], input=rendered, text=True, check=True)


if __name__ == "__main__":
    main()
