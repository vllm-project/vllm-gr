# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Device-free contracts for the MLU runtime integration."""

from argparse import Namespace
from types import SimpleNamespace
from unittest import mock

import pytest
import yaml
from packaging.version import Version

from tests.helpers.paths import REPO_ROOT
from vllm_gr.platforms.mlu.environment import _MLU_RUNTIME_VERSIONS, check_mlu_runtime

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]

_PINNED_RUNTIME = {
    "vllm": "0.34.0+mlu0.18.1.pt214",
    "vllm-mlu": "0.18.1+vllm0.34.0.pt214",
    "torch": "2.14.0+cpu",
    "torch-mlu": "1.35.1+torch2.14.0",
    "triton": "3.4.0+mlu2.1.4",
    "torch-mlu-ops": "1.15.1+torch2.14.0",
}


def test_check_env_cli_accepts_only_paired_mlu_runtime(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from vllm_gr.entrypoints.cli.check_env import CheckEnvSubcommand

    versions = _PINNED_RUNTIME.copy()
    selected = SimpleNamespace(check_cli_environment=check_mlu_runtime)
    with (
        mock.patch("vllm_gr.platforms.get_current_gr_platform", return_value=selected),
        mock.patch("vllm_gr.platforms.compat.metadata.version", side_effect=versions.__getitem__),
    ):
        CheckEnvSubcommand.cmd(Namespace(npu=False))
        report = capsys.readouterr().out
        assert "environment check passed" in report
        for name, version in versions.items():
            assert f"  {name}: {version}\n" in report

        versions["vllm"] = "0.34.0"
        with pytest.raises(RuntimeError, match=r"MLU GR requires vllm build 0\.34\.0"):
            CheckEnvSubcommand.cmd(Namespace(npu=False))
        assert not capsys.readouterr().out


@pytest.mark.parametrize(  # type: ignore[misc]
    "version", ["1.14.1+torch2.14.0", "1.15.1", "1.16.0+torch2.14.0"]
)
def test_rejects_unqualified_torch_mlu_ops(version: str) -> None:
    versions = {**_PINNED_RUNTIME, "torch-mlu-ops": version}
    with (
        mock.patch("vllm_gr.platforms.compat.metadata.version", side_effect=versions.__getitem__),
        pytest.raises(RuntimeError, match=r"torch-mlu-ops build 1\.15\.1\+torch2\.14\.0"),
    ):
        check_mlu_runtime()


def test_mlu_backend_inventory_matches_declared_runtime() -> None:
    from vllm_gr.patch import CORE_PATCH_IDS

    inventory_path = REPO_ROOT / "docs/design/patch_inventory.yaml"
    inventory = yaml.safe_load(inventory_path.read_text(encoding="utf-8"))
    mlu_ids = {
        patch["id"]
        for patch in inventory["patches"]
        if patch["scope"] == "backend" and patch["backend_id"] == "mlu"
    }
    assert "GR-PATCH-025" in mlu_ids
    assert mlu_ids.isdisjoint(CORE_PATCH_IDS)

    runtime = inventory["current_runtime"]["mlu"]
    for distribution, key in (("vllm", "vllm"), ("vllm-mlu", "vllm_mlu")):
        assert Version(_MLU_RUNTIME_VERSIONS[distribution]).public == runtime[key]
