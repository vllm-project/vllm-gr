# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CPU-only unit tests for GROpsBundle contracts, bundles, SSOT, and import guards."""

from __future__ import annotations

import ast
import subprocess
import sys
from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest

from tests.helpers.ascend_platform import AscendGRPlatform
from tests.helpers.cuda_platform import CudaGRPlatform
from tests.helpers.native_platform import native_platform
from tests.helpers.paths import REPO_ROOT
from vllm_gr import platforms as gr_platforms
from vllm_gr.ops.contracts import (
    BackendCapabilities,
    BeamAttnOps,
    BeamStepOps,
    ConstraintOps,
    GROpsBundle,
    OpsBundleProvider,
    OpsProbeReport,
)
from vllm_gr.ops.cuda import CudaOpsBundle
from vllm_gr.ops.npu import NpuOpsBundle
from vllm_gr.platforms import interface as platform_interface
from vllm_gr.platforms import probe_ops_report, resolve_ops_bundle
from vllm_gr.platforms.interface import GRPlatform, UnspecifiedGRPlatform

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def _collect_imports(node: ast.AST) -> list[str]:
    """Collect module names imported inside an AST node."""
    imported: list[str] = []
    for child in ast.walk(node):
        if isinstance(child, ast.Import):
            for alias in child.names:
                imported.append(alias.name)
        elif isinstance(child, ast.ImportFrom):
            if child.module is not None:
                imported.append(child.module)
    return imported


def _collect_top_level_imports(tree: ast.Module) -> list[str]:
    """Collect module-level imports (excluding imports nested inside defs/classes)."""
    imported: list[str] = []
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            imported.extend(_collect_imports(stmt))
    return imported


def _matches_forbidden(module_name: str, forbidden: tuple[str, ...]) -> bool:
    return any(
        module_name == prefix or module_name.startswith(prefix + ".") for prefix in forbidden
    )


def test_platform_exports_ops_bundle_contracts() -> None:
    assert gr_platforms.OpsBundleProvider is OpsBundleProvider
    assert gr_platforms.GROpsBundle is GROpsBundle
    assert platform_interface.OpsBundleProvider is OpsBundleProvider
    assert platform_interface.GROpsBundle is GROpsBundle


def test_cuda_and_npu_bundles_satisfy_contracts_and_probe_safely_on_cpu() -> None:
    cuda_platform = CudaGRPlatform()
    npu_platform = AscendGRPlatform()

    assert isinstance(cuda_platform, OpsBundleProvider)
    assert isinstance(npu_platform, OpsBundleProvider)

    cuda_bundle = cuda_platform.get_ops_bundle()
    npu_bundle = npu_platform.get_ops_bundle()

    assert isinstance(cuda_bundle, CudaOpsBundle)
    assert isinstance(npu_bundle, NpuOpsBundle)

    for bundle, expected_id in ((cuda_bundle, "cuda"), (npu_bundle, "ascend")):
        assert isinstance(bundle, GROpsBundle)
        assert isinstance(bundle.beam_step, BeamStepOps)
        assert isinstance(bundle.constraint, ConstraintOps)
        assert isinstance(bundle.beam_attn, BeamAttnOps)
        assert bundle.backend_id == expected_id
        assert isinstance(bundle.capabilities, BackendCapabilities)

        report = bundle.probe()
        assert isinstance(report, OpsProbeReport)
        assert report.backend_id == expected_id
        assert isinstance(report.available, bool)
        assert isinstance(report.capabilities, BackendCapabilities)
        env_report = report.to_env_report()
        assert env_report["ops_backend"] == expected_id
        assert env_report["ops_available"] in ("true", "false")
        assert "ops_capabilities" in env_report
        assert "ops_kv_layouts" in env_report
        if not report.available:
            with pytest.raises(RuntimeError, match=expected_id):
                report.require_available()


def test_ops_probe_report_require_available_and_env_formatting() -> None:
    caps = BackendCapabilities(
        supports_beam_attn=True,
        supports_beam_step=True,
        supports_constrained_topk=False,
        supports_unconstrained_topk=True,
        supports_graph_capture=False,
        supports_stream_core_limits=True,
        kv_layouts=("paged_shared+contiguous_unshared",),
    )
    ok_report = OpsProbeReport(
        backend_id="custom",
        available=True,
        capabilities=caps,
        details={"driver": "1.0"},
    )
    ok_report.require_available()
    env = ok_report.to_env_report()
    assert env == {
        "ops_backend": "custom",
        "ops_available": "true",
        "ops_capabilities": "beam_attn,beam_step,unconstrained_topk,stream_core_limits",
        "ops_kv_layouts": "paged_shared+contiguous_unshared",
        "ops_driver": "1.0",
    }

    bad_report = OpsProbeReport(
        backend_id="custom",
        available=False,
        capabilities=caps,
        errors=("missing device",),
    )
    with pytest.raises(RuntimeError, match="missing device"):
        bad_report.require_available()
    assert bad_report.to_env_report()["ops_errors"] == "missing device"


def test_npu_probe_detects_mocked_runtime_and_stream_core_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.ops.npu import bundle as npu_bundle_mod

    def _noop(*_args: Any, **_kwargs: Any) -> None:
        return None

    fake_torch_npu = SimpleNamespace(
        npu=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 8,
            set_stream_limit=_noop,
        )
    )
    fake_modules: dict[str, Any] = {
        "torch_npu": fake_torch_npu,
        "triton._C.libtriton.ascend": SimpleNamespace(),
        "vllm_gr.ops.npu.beam_ops": SimpleNamespace(is_available=lambda: True),
        "vllm_gr.ops.npu.rec_constrained_topk": SimpleNamespace(is_available=lambda: True),
    }

    monkeypatch.setattr(npu_bundle_mod, "import_module", lambda name: fake_modules[name])
    report = NpuOpsBundle().probe()
    assert report.available is True
    assert report.errors == ()
    assert report.capabilities.supports_beam_attn is True
    assert report.capabilities.supports_beam_step is True
    assert report.capabilities.supports_constrained_topk is True
    assert report.capabilities.supports_unconstrained_topk is True
    assert report.capabilities.supports_graph_capture is True
    assert report.capabilities.supports_stream_core_limits is True
    assert report.details["torch_npu"] == "available (devices=8)"
    assert report.details["stream_core_limits"] == "available"

    # Without set_stream_limit on torch_npu.npu or torch.npu, stream limit capability is False.
    fake_torch_npu.npu = SimpleNamespace(is_available=lambda: True, device_count=lambda: 1)
    fake_modules["torch"] = SimpleNamespace()
    report_no_limit = NpuOpsBundle().probe()
    assert report_no_limit.available is True
    assert report_no_limit.capabilities.supports_stream_core_limits is False
    assert report_no_limit.details["stream_core_limits"] == "unavailable"


def test_cuda_probe_detects_mocked_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.ops.cuda import bundle as cuda_bundle_mod

    fake_modules: dict[str, Any] = {
        "torch": SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 2)
        ),
        "triton": SimpleNamespace(__version__="3.6.0"),
        "vllm_gr.ops.cuda.beam_selection": SimpleNamespace(),
        "vllm_gr.ops.cuda.beam_kv_cache": SimpleNamespace(),
        "vllm_gr.ops.cuda.beam_kv_reorder": SimpleNamespace(),
        "vllm_gr.ops.cuda.rec_constrained_topk": SimpleNamespace(),
        "vllm_gr.ops.cuda.unconstrained_topk": SimpleNamespace(),
        "vllm_gr.v1.attention.backends.beam_attn_gpu": SimpleNamespace(is_available=lambda: True),
    }
    monkeypatch.setattr(cuda_bundle_mod, "import_module", lambda name: fake_modules[name])

    report = CudaOpsBundle().probe()
    assert report.available is True
    assert report.errors == ()
    assert report.capabilities.supports_beam_attn is True
    assert report.capabilities.supports_beam_step is True
    assert report.capabilities.supports_constrained_topk is True
    assert report.capabilities.supports_unconstrained_topk is True
    assert report.capabilities.supports_graph_capture is True
    assert report.capabilities.supports_stream_core_limits is False
    assert report.details["torch_cuda"] == "available (devices=2)"
    assert report.details["triton"] == "available (3.6.0)"


def test_out_of_tree_ops_bundle_provider_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm.platforms

    class MockBeamStepOps:
        def beam_search_group(self, *args: Any, **kwargs: Any) -> str:
            return "mock-group"

        def beam_search_rec_final_select(self, *args: Any, **kwargs: Any) -> str:
            return "mock-final"

        def cache_unshared_kv(self, *args: Any, **kwargs: Any) -> str:
            return "mock-cache"

        def select_unshared_kv(self, *args: Any, **kwargs: Any) -> str:
            return "mock-select"

    class MockConstraintOps:
        def rec_constrained_topk(self, *args: Any, **kwargs: Any) -> str:
            return "mock-constrained"

        def unconstrained_topk(self, *args: Any, **kwargs: Any) -> str:
            return "mock-unconstrained"

    class MockBeamAttnOps:
        def is_available(self) -> bool:
            return True

        def reshape_and_cache(self, *args: Any, **kwargs: Any) -> str:
            return "mock-reshape"

        def prefill_attention(self, *args: Any, **kwargs: Any) -> str:
            return "mock-prefill"

        def cascade_attention(self, *args: Any, **kwargs: Any) -> str:
            return "mock-cascade"

    mock_caps = BackendCapabilities(
        supports_beam_attn=True,
        supports_beam_step=True,
        supports_constrained_topk=True,
        supports_unconstrained_topk=True,
        supports_graph_capture=False,
        supports_stream_core_limits=False,
        kv_layouts=("oot_custom",),
    )

    @dataclass(frozen=True)
    class MockOotBundle:
        backend_id: str = "oot_mock"
        capabilities: BackendCapabilities = mock_caps
        beam_step: BeamStepOps = MockBeamStepOps()
        constraint: ConstraintOps = MockConstraintOps()
        beam_attn: BeamAttnOps = MockBeamAttnOps()

        def probe(self) -> OpsProbeReport:
            return OpsProbeReport(
                backend_id=self.backend_id,
                available=True,
                capabilities=self.capabilities,
                details={"plugin": "oot_mock_v1"},
            )

    class MockOotPlatform(GRPlatform):  # type: ignore[misc]
        backend_id = "oot_mock"
        device_type = "vendor"

        def get_ops_bundle(self) -> GROpsBundle:
            return MockOotBundle()

    class PlainOotPlatform(GRPlatform):  # type: ignore[misc]
        backend_id = "no_bundle"
        device_type = "vendor"

    monkeypatch.setattr(
        vllm.platforms,
        "current_platform",
        native_platform("UNSPECIFIED", "unknown"),
    )
    assert resolve_ops_bundle() is None
    assert probe_ops_report() is None
    assert resolve_ops_bundle(UnspecifiedGRPlatform()) is None
    assert probe_ops_report(UnspecifiedGRPlatform()) is None
    assert resolve_ops_bundle(PlainOotPlatform()) is None
    assert probe_ops_report(PlainOotPlatform()) is None

    oot = MockOotPlatform()
    assert isinstance(oot, OpsBundleProvider)

    def _get_oot_platform(*, required: bool = True) -> GRPlatform:
        del required
        return oot

    monkeypatch.setattr(gr_platforms, "get_current_gr_platform", _get_oot_platform)

    resolved = resolve_ops_bundle()
    assert isinstance(resolved, GROpsBundle)
    assert resolved.backend_id == "oot_mock"
    assert resolved.beam_step.beam_search_group() == "mock-group"
    assert resolved.constraint.rec_constrained_topk() == "mock-constrained"
    assert resolved.beam_attn.prefill_attention() == "mock-prefill"

    report = probe_ops_report()
    assert report is not None
    assert report.available is True
    assert report.to_env_report()["ops_plugin"] == "oot_mock_v1"


def test_ast_import_guards_on_contracts_and_bundles() -> None:
    contracts_path = REPO_ROOT / "vllm_gr" / "ops" / "contracts.py"
    contracts_tree = ast.parse(contracts_path.read_text(encoding="utf-8"))
    forbidden_in_contracts = (
        "torch",
        "torch_npu",
        "triton",
        "xllm_ops",
        "custom_ops_lib",
        "vllm",
        "vllm_ascend",
        "vllm_gr.v1.engine",
        "vllm_gr.v1.core.sched",
        "vllm.config",
    )
    contract_imports = _collect_imports(contracts_tree)
    violations = [
        mod for mod in contract_imports if _matches_forbidden(mod, forbidden_in_contracts)
    ]
    assert violations == [], f"Forbidden imports in contracts.py: {violations}"

    forbidden_top_level_in_bundles = (
        "torch",
        "torch_npu",
        "triton",
        "xllm_ops",
        "custom_ops_lib",
        "vllm",
        "vllm_ascend",
        "vllm_gr.v1",
        "vllm_gr.ops.cuda.beam_selection",
        "vllm_gr.ops.cuda.beam_kv_cache",
        "vllm_gr.ops.cuda.beam_kv_reorder",
        "vllm_gr.ops.cuda.rec_constrained_topk",
        "vllm_gr.ops.cuda.unconstrained_topk",
        "vllm_gr.ops.npu.beam_ops",
        "vllm_gr.ops.npu.rec_constrained_topk",
        "vllm_gr.ops.npu.unconstrained_topk",
    )
    for rel_path in (
        Path("vllm_gr/ops/cuda/bundle.py"),
        Path("vllm_gr/ops/npu/bundle.py"),
    ):
        tree = ast.parse((REPO_ROOT / rel_path).read_text(encoding="utf-8"))
        top_imports = _collect_top_level_imports(tree)
        bad = [
            mod for mod in top_imports if _matches_forbidden(mod, forbidden_top_level_in_bundles)
        ]
        assert bad == [], f"Eager vendor/SDK top-level imports in {rel_path}: {bad}"


def test_bundle_and_contract_imports_stay_hardware_free_in_subprocess() -> None:
    code = """
import sys
import vllm_gr.ops
import vllm_gr.ops.contracts
import vllm_gr.ops.cuda
import vllm_gr.ops.npu
import vllm_gr.platforms

for mod in ("torch", "torch_npu", "triton", "vllm", "vllm_ascend", "custom_ops_lib"):
    assert mod not in sys.modules, mod

assert vllm_gr.platforms.GROpsBundle is vllm_gr.ops.contracts.GROpsBundle
assert vllm_gr.platforms.OpsBundleProvider is vllm_gr.ops.contracts.OpsBundleProvider
assert vllm_gr.ops.cuda.CudaOpsBundle().backend_id == "cuda"
assert vllm_gr.ops.npu.NpuOpsBundle().backend_id == "ascend"
"""
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_check_env_merges_ops_probe_report_ssot(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import vllm.platforms

    from vllm_gr.entrypoints.cli.check_env import CheckEnvSubcommand

    fake_bundle = mock.Mock()
    fake_bundle.probe.return_value = OpsProbeReport(
        backend_id="cuda",
        available=False,
        capabilities=BackendCapabilities(
            supports_beam_attn=False,
            supports_beam_step=False,
            supports_constrained_topk=False,
            supports_unconstrained_topk=False,
            supports_graph_capture=False,
            supports_stream_core_limits=False,
            kv_layouts=("paged_shared+contiguous_unshared",),
        ),
        details={"torch_cuda": "unavailable"},
        errors=("torch.cuda.is_available() is False",),
    )

    monkeypatch.setattr(vllm.platforms, "current_platform", native_platform("CUDA", "cuda"))
    with (
        mock.patch(
            "vllm_gr.platforms.compat.check_vllm_runtime",
            return_value={"vllm": "0.30.0"},
        ),
        mock.patch.object(CudaGRPlatform, "get_ops_bundle", return_value=fake_bundle),
    ):
        CheckEnvSubcommand.cmd(Namespace(npu=False))

    fake_bundle.probe.assert_called_once_with()
    output = capsys.readouterr().out
    assert "vLLM-GR environment check passed" in output
    assert "platform: cuda" in output
    assert "ops_backend: cuda" in output
    assert "ops_available: false" in output
    assert "ops_torch_cuda: unavailable" in output
    assert "ops_kv_layouts: paged_shared+contiguous_unshared" in output
