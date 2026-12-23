# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Validate all pipelines after expanding GR hardware presets, without uploading."""

import json
import runpy
import sys
from pathlib import Path

import yaml
from jsonschema import Draft7Validator

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = ROOT / "tools/ci/buildkite-schema.json"


def validate(root: Path = ROOT) -> list[str]:
    uploader = runpy.run_path(str(root / ".buildkite/common/scripts/upload_pipeline.py"))
    presets = yaml.safe_load(uploader["HARDWARE_PATH"].read_text(encoding="utf-8"))[
        "mirror_hardwares"
    ]
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    Draft7Validator.check_schema(schema)
    validator = Draft7Validator(schema)
    errors = []
    for path in sorted((root / ".buildkite").rglob("*.yml")) + sorted(
        (root / ".buildkite").rglob("*.yaml")
    ):
        try:
            pipeline = yaml.safe_load(path.read_text(encoding="utf-8"))
            if path.name == "ci_mirror_hardwares.yml":
                continue
            # Upstream deliberately allows extension keys at the root. Enforce
            # the project's supported fields without modifying the vendored schema.
            unknown = set(pipeline) - schema["properties"].keys()
            if unknown:
                errors.append(
                    f"{path.relative_to(root)}: unknown top-level fields: {', '.join(sorted(unknown))}"
                )
            if path == root / ".buildkite/pipeline.yml":
                entries = [
                    step
                    for step in pipeline.get("steps", [])
                    if isinstance(step, dict) and step.get("key") == "select-ci-steps"
                ]
                if not entries:
                    errors.append(f"{path.relative_to(root)}: missing select-ci-steps entry step")
                for step in entries:
                    command = step.get("command", step.get("commands"))
                    parts = command if isinstance(command, list) else [command]
                    if not any(isinstance(part, str) and part.strip() for part in parts):
                        errors.append(
                            f"{path.relative_to(root)}: select-ci-steps requires a nonempty command or commands"
                        )
            else:
                if path == root / ".buildkite/ci-steps.yml":
                    # Validate the largest Ready selection, including its Merge job references.
                    uploader["add_ready_e2e"](pipeline["steps"], set(uploader["READY_E2E"]))
                uploader["expand_steps"](pipeline["steps"], presets)
            for error in validator.iter_errors(pipeline):
                leaves = []

                def descend(item):
                    if item.context:
                        children = item.context
                        # Match the step shape before ranking nested diagnostics.
                        if item.validator == "anyOf" and isinstance(item.instance, dict):
                            step = item.instance
                            branch = None
                            if "group" in step:
                                branch = "groupStep"
                            elif isinstance(step.get("command", step.get("commands")), (str, list)):
                                branch = "commandStep"
                            if branch:
                                indices = {
                                    i
                                    for i, option in enumerate(item.validator_value)
                                    if option.get("$ref") == f"#/definitions/{branch}"
                                }
                                children = [
                                    c
                                    for c in children
                                    if c.schema_path and c.schema_path[0] in indices
                                ] or children
                        for child in children:
                            descend(child)
                    else:
                        leaves.append(item)

                descend(error)
                depth = max(len(item.absolute_path) for item in leaves)
                details = [item for item in leaves if len(item.absolute_path) == depth]
                for detail in details:
                    location = "/".join(map(str, detail.absolute_path))
                    errors.append(f"{path.relative_to(root)}:{location}: {detail.message}")
        except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as error:
            errors.append(f"{path.relative_to(root)}: {error}")
    return errors


if __name__ == "__main__":
    failures = validate()
    print("\n".join(failures) if failures else "All rendered Buildkite pipelines match the schema.")
    sys.exit(bool(failures))
