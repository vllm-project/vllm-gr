# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Check the independent Ascend plugin's distribution contract."""

import tomllib
from importlib import metadata
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

_EXPECTED_ENTRY_POINTS = {
    ("vllm.platform_plugins", "vllm_gr_ascend"): "vllm_gr_ascend:register",
    ("vllm_gr.platform_plugins", "vllm_gr_ascend"): "vllm_gr_ascend:register_gr",
}


def _assert_requirements(requirements):
    parsed = {
        canonicalize_name(req.name): str(req.specifier) for req in map(Requirement, requirements)
    }
    assert parsed["vllm"] == "==0.34.0"
    assert parsed["torch"] == "==2.10.0"
    assert parsed["torch-npu"] == "==2.10.0.post7"
    assert "vllm-ascend" not in parsed


@pytest.mark.l1
def test_ascend_project_metadata():
    project_path = Path(__file__).resolve().parents[2] / "plugins/ascend/pyproject.toml"
    project = tomllib.loads(project_path.read_text())["project"]
    assert canonicalize_name(project["name"]) == "vllm-gr-ascend"
    assert {
        (group, name): value
        for group, entries in project["entry-points"].items()
        for name, value in entries.items()
    } == _EXPECTED_ENTRY_POINTS
    _assert_requirements(project["dependencies"])


@pytest.mark.l1
def test_ascend_installed_distribution_metadata():
    try:
        dist = metadata.distribution("vllm-gr-ascend")
    except metadata.PackageNotFoundError:
        pytest.skip("Ascend plugin not installed; source metadata tested separately")
    assert canonicalize_name(dist.metadata["Name"]) == "vllm-gr-ascend"
    assert {
        (entry.group, entry.name): entry.value for entry in dist.entry_points
    } == _EXPECTED_ENTRY_POINTS
    _assert_requirements(dist.requires or [])
