# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Check the in-tree native Ascend backend's distribution contract."""

from __future__ import annotations

import tomllib
from importlib import metadata
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

_ENTRY = "vllm_gr.platforms.npu:register"
_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_ascend_project_metadata() -> None:
    project = tomllib.loads((_ROOT / "pyproject.toml").read_text())["project"]
    assert canonicalize_name(project["name"]) == "vllm-gr"
    assert project["entry-points"]["vllm.platform_plugins"]["vllm_gr_ascend"] == _ENTRY
    requirements = {
        canonicalize_name(req.name): str(req.specifier)
        for line in (_ROOT / "requirements/npu.txt").read_text().splitlines()
        if (s := line.strip()) and not s.startswith(("#", "-"))
        for req in [Requirement(s)]
    }
    docker = (_ROOT / "docker/Dockerfile.npu.ci").read_text()
    assert "VLLM_GR_TARGET_DEVICE=npu" in docker
    assert "version('vllm') == '0.34.0+empty'" in docker
    assert requirements["vllm"] == "==0.34.0"
    assert requirements["torch"] == "==2.10.0"
    assert requirements["torch-npu"] == "==2.10.0.post7"
    assert "vllm-ascend" not in requirements


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_ascend_installed_distribution_metadata() -> None:
    try:
        dist = metadata.distribution("vllm-gr")
    except metadata.PackageNotFoundError:
        pytest.skip("vLLM-GR not installed; source metadata tested separately")
    assert any(
        entry.group == "vllm.platform_plugins"
        and entry.name == "vllm_gr_ascend"
        and entry.value == _ENTRY
        for entry in dist.entry_points
    )
    assert not any(
        canonicalize_name(Requirement(req).name) in {"vllm-ascend", "vllm-gr-ascend"}
        for req in dist.requires or []
    )
