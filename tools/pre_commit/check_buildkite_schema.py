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
            uploader["expand_steps"](pipeline["steps"], presets)
            for error in validator.iter_errors(pipeline):
                location = "/".join(map(str, error.absolute_path))
                errors.append(f"{path.relative_to(root)}:{location}: {error.message}")
        except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as error:
            errors.append(f"{path.relative_to(root)}: {error}")
    return errors


if __name__ == "__main__":
    failures = validate()
    print("\n".join(failures) if failures else "All rendered Buildkite pipelines match the schema.")
    sys.exit(bool(failures))
