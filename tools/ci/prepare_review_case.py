# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Prepare one historical review from local Git objects without checking it out."""

import argparse
import hashlib
import json
import os
import subprocess
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

CASES = Path(__file__).with_name("review_cases")


def check_fields(record: object, **fields: type) -> None:
    if not isinstance(record, dict):
        raise ValueError("Expected a JSON object")
    if set(record) != set(fields):
        raise ValueError(f"Unexpected or missing fields: {sorted(set(record) ^ set(fields))}")
    # A nested object in a text field could carry private annotations.
    for key, expected in fields.items():
        if type(record[key]) is not expected:
            raise ValueError(f"Expected {expected.__name__} for {key}")


def load_case(pr: int) -> dict[str, Any]:
    case: dict[str, Any] = json.loads((CASES / f"{pr}.json").read_text(encoding="utf-8"))
    check_fields(
        case,
        pr=int,
        base=str,
        head=str,
        cutoff_utc=str,
        changed_files=int,
        scope=str,
        static_check=dict,
        other_ci=str,
        artifacts=str,
        author_evidence=list,
    )
    check = case["static_check"]
    merge_type: type = str
    if check.get("conclusion") == "action_required":
        merge_type = type(None)
    check_fields(check, url=str, conclusion=str, tested_merge=merge_type)
    if case["pr"] != pr:
        raise ValueError("Case number does not match the file name")
    for key in ("base", "head"):
        sha = case[key]
        if len(sha) != 40 or any(c not in "0123456789abcdef" for c in sha):
            raise ValueError(f"Expected a full commit SHA for {key}")
    cutoff = datetime.strptime(case["cutoff_utc"], "%Y-%m-%dT%H:%M:%SZ")
    for report in case["author_evidence"]:
        check_fields(report, source=str, updated_utc=str, revision=str, observation=str)
        if datetime.strptime(report["updated_utc"], "%Y-%m-%dT%H:%M:%SZ") > cutoff:
            raise ValueError(f"Evidence after cutoff in {report['source']}")
    return case


def read_patch(repo: Path, base: str, head: str, changed_files: int) -> bytes:
    # Inherited GIT_DIR or GIT_DIFF_OPTS can override the repository or patch options.
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env.update(
        GIT_NO_LAZY_FETCH="1",
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_ATTR_NOSYSTEM="1",
        GIT_ATTR_SOURCE=base,
    )
    objects = subprocess.check_output(
        ["git", "rev-parse", "--path-format=absolute", "--git-path", "objects"], cwd=repo, env=env
    )
    # info/attributes takes precedence even over GIT_ATTR_SOURCE. Share only objects.
    with TemporaryDirectory() as directory:

        def git(*args: str) -> bytes:
            return subprocess.check_output(
                ["git", "--no-replace-objects", *args], cwd=directory, env=env
            )

        git("init", "--bare", "--quiet", "--template=")
        (Path(directory) / "objects/info/alternates").write_bytes(objects)
        return _diff(git, base, head, changed_files)


def _diff(git: Callable[..., bytes], base: str, head: str, changed_files: int) -> bytes:
    try:
        ancestor = git("merge-base", base, head).decode().strip()
    except subprocess.CalledProcessError as error:
        raise ValueError(
            "Check that the clone has both commits and their history. Try\n"
            f"git fetch --no-tags https://github.com/vllm-project/vllm-gr.git {base} {head}"
        ) from error
    if ancestor != base:
        raise ValueError("The pinned base is not the merge base")
    # Local display preferences can change the input hash even when the patch applies.
    diff = (
        "-c",
        "diff.suppressBlankEmpty=false",
        "-c",
        f"core.attributesFile={os.devnull}",
        "diff",
        f"-O{os.devnull}",
        "--no-ext-diff",
        "--no-textconv",
        "--no-color",
        "-M50%",
    )
    span = f"{base}...{head}"
    if git(*diff, "--name-only", "-z", span).count(b"\0") != changed_files:
        raise ValueError("Changed file count differs from the frozen snapshot")
    return git(
        *diff,
        "--binary",
        "--full-index",
        "--src-prefix=a/",
        "--dst-prefix=b/",
        "--unified=3",
        "--inter-hunk-context=0",
        "--diff-algorithm=myers",
        "--indent-heuristic",
        span,
    )


def prepare(pr: int, output: Path, repo: Path) -> None:
    case = load_case(pr)
    patch = read_patch(repo, case["base"], case["head"], case["changed_files"])
    # Keep the live job link in the curator's record only.
    del case["static_check"]["url"]
    evidence = (json.dumps(case, indent=2) + "\n").encode()
    template = (CASES / "annotation.template.md").read_text(encoding="utf-8")
    annotation = template.format(
        pr=pr,
        base=case["base"],
        head=case["head"],
        cutoff=case["cutoff_utc"],
        evidence=hashlib.sha256(evidence).hexdigest(),
        patch=hashlib.sha256(patch).hexdigest(),
    )
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    inputs = output / "input"
    inputs.mkdir()
    (inputs / "evidence.json").write_bytes(evidence)
    (inputs / "change.diff").write_bytes(patch)
    (output / "annotation.md").write_text(annotation, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pr", type=int, choices=sorted(int(p.stem) for p in CASES.glob("*.json")))
    parser.add_argument("--output", required=True, type=Path, help="New directory for one case")
    args = parser.parse_args()
    try:
        prepare(args.pr, args.output, Path.cwd())
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
