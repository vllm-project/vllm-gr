# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CPU-only unit tests for GROpsBundle contracts, bundles, SSOT, and import guards."""

from __future__ import annotations

import ast
import subprocess
import sys
from argparse import Namespace
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import IntEnum
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest import mock

import pytest
import torch

from tests.helpers.cuda_platform import CudaGRPlatform
from tests.helpers.native_platform import native_platform
from tests.helpers.paths import REPO_ROOT
from vllm_gr import platforms as gr_platforms
from vllm_gr.constraints.backend import ConstraintOutput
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
from vllm_gr.platforms import interface as platform_interface
from vllm_gr.platforms import probe_ops_report, resolve_ops_bundle
from vllm_gr.platforms.interface import GRPlatform, UnspecifiedGRPlatform
from vllm_gr.platforms.npu.gr_platform import AscendGRPlatform
from vllm_gr.platforms.npu.ops import NpuOpsBundle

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
    from vllm_gr.platforms.npu.ops import bundle as npu_bundle_mod

    def _noop(*_args: Any, **_kwargs: Any) -> None:
        return None

    fake_torch_npu = SimpleNamespace(
        npu=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 8,
            set_stream_limit=_noop,
        )
    )
    available_xllm_ops = {
        "cache_unshared_kv",
        "x_attention",
        "select_unshared_kv",
        "beam_search_group",
        "beam_search_rec_final_select",
        "rec_constrained_topk",
    }
    fake_modules: dict[str, Any] = {
        "torch_npu": fake_torch_npu,
        "triton._C.libtriton.ascend": SimpleNamespace(),
        "vllm_gr.platforms.npu.ops.xllm": SimpleNamespace(
            has_op=lambda name: name in available_xllm_ops
        ),
        "vllm_gr.platforms.npu.ops.candidate_topk": SimpleNamespace(select_npu_candidates=_noop),
    }

    monkeypatch.setattr(npu_bundle_mod, "import_module", lambda name: fake_modules[name])
    report = NpuOpsBundle().probe()
    assert report.available is True
    assert report.errors == ()
    assert report.capabilities.supports_beam_attn is False
    assert report.capabilities.supports_beam_step is True
    assert report.capabilities.supports_constrained_topk is True
    assert report.capabilities.supports_unconstrained_topk is True
    assert report.capabilities.supports_graph_capture is True
    assert report.capabilities.supports_stream_core_limits is True
    assert report.details["torch_npu"] == "available (devices=8)"
    assert report.details["candidate_topk"] == "available"
    assert report.details["beam_attn"].startswith("unavailable")
    assert report.details["stream_core_limits"] == "available"

    # Partial xLLM bindings missing beam_search_group / beam_search_rec_final_select
    # must not advertise supports_beam_step.
    available_xllm_ops.discard("beam_search_group")
    available_xllm_ops.discard("beam_search_rec_final_select")
    report_partial_beam = NpuOpsBundle().probe()
    assert report_partial_beam.available is True
    assert report_partial_beam.capabilities.supports_beam_step is False
    assert "beam_search_group" in report_partial_beam.details["beam_ops"]
    assert "beam_search_rec_final_select" in report_partial_beam.details["beam_ops"]
    available_xllm_ops.update({"beam_search_group", "beam_search_rec_final_select"})

    # Missing rec_constrained_topk must mark supports_constrained_topk False.
    available_xllm_ops.discard("rec_constrained_topk")
    report_no_rec_topk = NpuOpsBundle().probe()
    assert report_no_rec_topk.available is True
    assert report_no_rec_topk.capabilities.supports_constrained_topk is False
    assert "rec_constrained_topk" in report_no_rec_topk.details["rec_constrained_topk"]
    available_xllm_ops.add("rec_constrained_topk")

    # Without candidate_topk, unconstrained_topk capability is False.
    saved_candidate_topk = fake_modules.pop("vllm_gr.platforms.npu.ops.candidate_topk")
    report_no_candidate_topk = NpuOpsBundle().probe()
    assert report_no_candidate_topk.available is True
    assert report_no_candidate_topk.capabilities.supports_unconstrained_topk is False
    assert report_no_candidate_topk.details["candidate_topk"].startswith("unavailable")
    fake_modules["vllm_gr.platforms.npu.ops.candidate_topk"] = saved_candidate_topk

    # supports_beam_attn is derived from NpuBeamAttnOps.is_available().
    with mock.patch.object(npu_bundle_mod.NpuBeamAttnOps, "is_available", return_value=True):
        report_with_beam_attn = NpuOpsBundle().probe()
    assert report_with_beam_attn.capabilities.supports_beam_attn is True
    assert report_with_beam_attn.details["beam_attn"] == "available"

    # If device_count() raises after is_available() returns True, report unavailable.
    def _boom_device_count() -> int:
        raise RuntimeError("npu driver query failed")

    fake_torch_npu.npu = SimpleNamespace(
        is_available=lambda: True,
        device_count=_boom_device_count,
        set_stream_limit=_noop,
    )
    report_count_err = NpuOpsBundle().probe()
    assert report_count_err.available is False
    assert report_count_err.capabilities.supports_beam_step is False
    assert report_count_err.details["torch_npu"] == "unavailable"
    assert any("npu driver query failed" in err for err in report_count_err.errors)
    with pytest.raises(RuntimeError, match="npu driver query failed"):
        report_count_err.require_available()

    # Zero reported devices must also mark the bundle unavailable.
    fake_torch_npu.npu = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 0,
        set_stream_limit=_noop,
    )
    report_zero_dev = NpuOpsBundle().probe()
    assert report_zero_dev.available is False
    assert report_zero_dev.capabilities.supports_beam_step is False
    assert report_zero_dev.details["torch_npu"] == "imported (devices=0)"
    with pytest.raises(RuntimeError, match="device_count"):
        report_zero_dev.require_available()

    # Without set_stream_limit on torch_npu.npu or torch.npu, stream limit capability is False.
    fake_torch_npu.npu = SimpleNamespace(is_available=lambda: True, device_count=lambda: 1)
    fake_modules["torch"] = SimpleNamespace()
    report_no_limit = NpuOpsBundle().probe()
    assert report_no_limit.available is True
    assert report_no_limit.capabilities.supports_stream_core_limits is False
    assert report_no_limit.details["stream_core_limits"] == "unavailable"


def test_npu_constraint_unconstrained_topk_adapts_candidate_topk_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.platforms.npu.ops import bundle as npu_bundle_mod

    candidate_topk_tree = ast.parse(
        (REPO_ROOT / "vllm_gr" / "platforms" / "npu" / "ops" / "candidate_topk.py").read_text(
            encoding="utf-8"
        )
    )
    defined_funcs = {
        node.name for node in candidate_topk_tree.body if isinstance(node, ast.FunctionDef)
    }
    assert "select_npu_candidates" in defined_funcs

    logits = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32)
    temperatures = torch.tensor([1.0], dtype=torch.float32)
    workspace = object()
    ids = torch.tensor([[2, 1]], dtype=torch.int32)
    logprobs = torch.tensor([[-0.4, -1.4]], dtype=torch.float32)
    valid_mask = torch.tensor([[True, True]], dtype=torch.bool)
    recorded: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def _fake_select_npu_candidates(
        *args: Any, **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        recorded.append((args, kwargs))
        return ids, logprobs, valid_mask

    fake_mod = SimpleNamespace(select_npu_candidates=_fake_select_npu_candidates)
    monkeypatch.setattr(
        npu_bundle_mod,
        "import_module",
        lambda name: fake_mod if name == "vllm_gr.platforms.npu.ops.candidate_topk" else None,
    )

    constraint = NpuOpsBundle().constraint
    result = constraint.unconstrained_topk(logits, temperatures, 2, workspace=workspace)
    assert isinstance(result, ConstraintOutput)
    assert result.token_ids is ids
    assert result.logprobs is logprobs
    assert result.valid_mask is valid_mask
    assert recorded == [((logits, temperatures, 2), {"workspace": workspace})]

    # Invalid temperature dimensions, device, dtype, or top_k must fail before kernel dispatch.
    recorded.clear()
    rows3_logits = torch.ones((3, 4), dtype=torch.float32)
    with pytest.raises(ValueError, match="temperatures"):
        constraint.unconstrained_topk(rows3_logits, torch.ones((2,), dtype=torch.float32), 2)
    with pytest.raises(ValueError, match="temperatures"):
        constraint.unconstrained_topk(logits, torch.ones((1, 1), dtype=torch.float32), 2)
    with pytest.raises(ValueError, match="temperatures"):
        constraint.unconstrained_topk(
            logits, torch.empty((1,), dtype=torch.float32, device="meta"), 2
        )
    with pytest.raises(TypeError, match="logits"):
        constraint.unconstrained_topk(torch.ones((1, 3), dtype=torch.float64), temperatures, 2)
    with pytest.raises(TypeError, match="temperatures"):
        constraint.unconstrained_topk(logits, torch.ones((1,), dtype=torch.float64), 2)
    with pytest.raises(ValueError, match="logits"):
        constraint.unconstrained_topk(torch.ones((3,), dtype=torch.float32), temperatures, 2)

    class _TopKEnum(IntEnum):
        TWO = 2

    for bad_top_k in (0, -1, True, 1.5, _TopKEnum.TWO):
        bad_k: Any = bad_top_k
        with pytest.raises(ValueError, match="top_k"):
            constraint.unconstrained_topk(logits, temperatures, bad_k)
    assert recorded == []


def test_cuda_constraint_unconstrained_topk_matches_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.ops.cuda import bundle as cuda_bundle_mod

    logits = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32)
    temperatures = torch.tensor([1.0], dtype=torch.float32)
    scratch_sentinel = object()
    alloc_calls: list[tuple[int, int, int, torch.device]] = []
    out_calls: list[tuple[Any, ...]] = []

    def _fake_alloc(rows: int, vocab_size: int, top_k: int, device: torch.device) -> object:
        alloc_calls.append((rows, vocab_size, top_k, device))
        return scratch_sentinel

    def _fake_unconstrained_topk_out(
        in_logits: torch.Tensor,
        in_temps: torch.Tensor,
        top_k: int,
        scratch: Any,
        out_ids: torch.Tensor,
        out_logprobs: torch.Tensor,
        out_valid: torch.Tensor,
        out_counts: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out_calls.append((in_logits, in_temps, top_k, scratch))
        out_ids.copy_(torch.tensor([[2, 1]], dtype=torch.int32))
        out_logprobs.copy_(torch.tensor([[-0.4, -1.4]], dtype=torch.float32))
        out_valid.copy_(torch.tensor([[True, True]], dtype=torch.bool))
        out_counts.copy_(torch.tensor([2], dtype=torch.int32))
        return out_ids, out_logprobs, out_valid, out_counts

    fake_mod = SimpleNamespace(
        allocate_unconstrained_topk_scratch=_fake_alloc,
        unconstrained_topk_out=_fake_unconstrained_topk_out,
    )
    monkeypatch.setattr(
        cuda_bundle_mod,
        "import_module",
        lambda name: fake_mod if name == "vllm_gr.ops.cuda.unconstrained_topk" else None,
    )

    constraint = CudaOpsBundle().constraint
    result = constraint.unconstrained_topk(logits, temperatures, 2)
    assert isinstance(result, ConstraintOutput)
    assert torch.equal(result.token_ids, torch.tensor([[2, 1]], dtype=torch.int32))
    assert torch.allclose(result.logprobs, torch.tensor([[-0.4, -1.4]], dtype=torch.float32))
    assert torch.equal(result.valid_mask, torch.tensor([[True, True]], dtype=torch.bool))
    assert alloc_calls == [(1, 3, 2, logits.device)]
    assert out_calls == [(logits, temperatures, 2, scratch_sentinel)]

    class _CudaTopKEnum(IntEnum):
        TWO = 2

    alloc_calls.clear()
    out_calls.clear()
    bad_cuda_k: Any = _CudaTopKEnum.TWO
    with pytest.raises(ValueError, match="top_k"):
        constraint.unconstrained_topk(logits, temperatures, bad_cuda_k)
    assert alloc_calls == []
    assert out_calls == []

    # Preallocated execution remains available via unconstrained_topk_out.
    out_ids = torch.empty((1, 2), dtype=torch.int32)
    out_logprobs = torch.empty((1, 2), dtype=torch.float32)
    out_valid = torch.empty((1, 2), dtype=torch.bool)
    out_counts = torch.empty((1,), dtype=torch.int32)
    raw = constraint.unconstrained_topk_out(
        logits,
        temperatures,
        2,
        scratch_sentinel,
        out_ids,
        out_logprobs,
        out_valid,
        out_counts,
    )
    assert raw == (out_ids, out_logprobs, out_valid, out_counts)


def test_npu_beam_attn_ops_availability_and_wrappers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.platforms.npu.ops import xllm as npu_xllm

    xattn_tree = ast.parse(
        (REPO_ROOT / "vllm_gr" / "platforms" / "npu" / "ops" / "xattention.py").read_text(
            encoding="utf-8"
        )
    )
    defined_funcs = {node.name for node in xattn_tree.body if isinstance(node, ast.FunctionDef)}
    assert "xattention_decode" in defined_funcs

    bundle = NpuOpsBundle()
    assert bundle.capabilities.supports_beam_attn is False
    assert bundle.beam_attn.is_available() is False

    with pytest.raises(NotImplementedError, match="reshape_and_cache"):
        bundle.beam_attn.reshape_and_cache()
    with pytest.raises(NotImplementedError, match="prefill_attention"):
        bundle.beam_attn.prefill_attention()
    with pytest.raises(NotImplementedError, match="cascade_attention"):
        bundle.beam_attn.cascade_attention()

    # Exercise x_attention step-tensor conversion and out-buffer copy/aliasing guards.
    seen_args: list[tuple[Any, ...]] = []

    def _fake_x_attention(*args: Any) -> torch.Tensor:
        seen_args.append(args)
        return torch.full_like(args[0], 2.5)

    monkeypatch.setattr(
        npu_xllm,
        "require_ops",
        lambda *_names: SimpleNamespace(x_attention=_fake_x_attention),
    )

    query = torch.ones((2, 2, 4), dtype=torch.float32)
    key_cache = torch.zeros((2, 4, 1, 4), dtype=torch.float32)
    value_cache = torch.zeros((2, 4, 1, 4), dtype=torch.float32)
    unshared_k = torch.zeros((2, 1, 3, 4), dtype=torch.float32)
    unshared_v = torch.zeros((2, 1, 3, 4), dtype=torch.float32)
    block_table = torch.zeros((1, 1), dtype=torch.int32)
    kvlen = torch.tensor([4], dtype=torch.int32)
    out = torch.zeros_like(query)

    res = bundle.beam_attn.x_attention(
        query,
        key_cache,
        value_cache,
        unshared_k,
        unshared_v,
        block_table,
        kvlen,
        2,
        0.5,
        out=out,
    )
    assert res is out
    assert torch.allclose(out, torch.full_like(query, 2.5))
    assert len(seen_args) == 1
    assert seen_args[0][6] is None
    assert isinstance(seen_args[0][8], torch.Tensor)
    assert seen_args[0][8].dtype == torch.int32 and seen_args[0][8].tolist() == [2]

    with pytest.raises(ValueError, match="share storage"):
        bundle.beam_attn.x_attention(
            query,
            key_cache,
            value_cache,
            unshared_k,
            unshared_v,
            block_table,
            kvlen,
            2,
            0.5,
            out=query,
        )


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

    # If device_count() raises after is_available() returns True, report unavailable.
    def _boom_cuda_count() -> int:
        raise RuntimeError("cuda driver query failed")

    fake_modules["torch"] = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, device_count=_boom_cuda_count)
    )
    report_err = CudaOpsBundle().probe()
    assert report_err.available is False
    assert report_err.capabilities.supports_beam_step is False
    assert report_err.details["torch_cuda"] == "unavailable"
    assert any("cuda driver query failed" in err for err in report_err.errors)
    with pytest.raises(RuntimeError, match="cuda driver query failed"):
        report_err.require_available()

    # Zero reported devices must also mark the bundle unavailable.
    fake_modules["torch"] = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 0)
    )
    report_zero = CudaOpsBundle().probe()
    assert report_zero.available is False
    assert report_zero.capabilities.supports_beam_step is False
    assert report_zero.details["torch_cuda"] == "unavailable (devices=0)"
    with pytest.raises(RuntimeError, match="device_count"):
        report_zero.require_available()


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

        def select_unshared_kv(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            return None

    class MockConstraintOps:
        def rec_constrained_topk(self, *args: Any, **kwargs: Any) -> str:
            return "mock-constrained"

        def unconstrained_topk(
            self, logits: Any, temperatures: Any, top_k: int
        ) -> ConstraintOutput:
            del logits, temperatures, top_k
            return ConstraintOutput(
                token_ids=torch.zeros((1, 1), dtype=torch.int32),
                logprobs=torch.zeros((1, 1), dtype=torch.float32),
                valid_mask=torch.ones((1, 1), dtype=torch.bool),
            )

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
        "vllm_gr.ops.onerec_decode",
        "vllm_gr.constraints",
        "vllm_gr.platforms.npu.ops.xllm",
        "vllm_gr.platforms.npu.ops.candidate_topk",
        "vllm_gr.platforms.npu.ops.xattention",
    )
    for rel_path in (
        Path("vllm_gr/ops/cuda/bundle.py"),
        Path("vllm_gr/platforms/npu/ops/bundle.py"),
    ):
        tree = ast.parse((REPO_ROOT / rel_path).read_text(encoding="utf-8"))
        top_imports = _collect_top_level_imports(tree)
        bad = [
            mod for mod in top_imports if _matches_forbidden(mod, forbidden_top_level_in_bundles)
        ]
        assert bad == [], f"Eager vendor/SDK top-level imports in {rel_path}: {bad}"

    npu_bundle_src = (REPO_ROOT / "vllm_gr" / "platforms" / "npu" / "ops" / "bundle.py").read_text(
        encoding="utf-8"
    )
    assert "beam_attn_npu" not in npu_bundle_src
    assert "vllm_gr.ops.npu" not in npu_bundle_src


def test_ops_package_preserves_callable_exports_across_import_orders() -> None:
    cases = (
        (
            "rec_constrained_topk_torch_then_rec_constrained_topk",
            "import sys\n"
            "from vllm_gr.ops import rec_constrained_topk_torch, rec_constrained_topk\n"
            "submod = sys.modules['vllm_gr.ops.rec_constrained_topk']\n"
            "assert callable(rec_constrained_topk)\n"
            "assert callable(rec_constrained_topk_torch)\n"
            "assert rec_constrained_topk is submod.rec_constrained_topk\n"
            "assert rec_constrained_topk_torch is submod.rec_constrained_topk_torch\n",
        ),
        (
            "rec_constrained_topk_then_rec_constrained_topk_torch",
            "import sys\n"
            "from vllm_gr.ops import rec_constrained_topk, rec_constrained_topk_torch\n"
            "submod = sys.modules['vllm_gr.ops.rec_constrained_topk']\n"
            "assert callable(rec_constrained_topk)\n"
            "assert callable(rec_constrained_topk_torch)\n"
            "assert rec_constrained_topk is submod.rec_constrained_topk\n"
            "assert rec_constrained_topk_torch is submod.rec_constrained_topk_torch\n",
        ),
        (
            "direct_import_rec_constrained_topk_submodule_first",
            "import sys\n"
            "import vllm_gr.ops.rec_constrained_topk\n"
            "import vllm_gr.ops as ops\n"
            "from vllm_gr.ops import rec_constrained_topk, rec_constrained_topk_torch\n"
            "submod = sys.modules['vllm_gr.ops.rec_constrained_topk']\n"
            "assert callable(rec_constrained_topk)\n"
            "assert callable(ops.rec_constrained_topk)\n"
            "assert rec_constrained_topk is submod.rec_constrained_topk\n"
            "assert rec_constrained_topk_torch is submod.rec_constrained_topk_torch\n",
        ),
        (
            "from_rec_constrained_topk_submodule_first",
            "import sys\n"
            "from vllm_gr.ops.rec_constrained_topk import rec_constrained_topk_torch\n"
            "from vllm_gr.ops import rec_constrained_topk\n"
            "submod = sys.modules['vllm_gr.ops.rec_constrained_topk']\n"
            "assert callable(rec_constrained_topk)\n"
            "assert callable(rec_constrained_topk_torch)\n"
            "assert rec_constrained_topk is submod.rec_constrained_topk\n",
        ),
        (
            "cache_unshared_kv_torch_then_cache_unshared_kv",
            "import sys\n"
            "from vllm_gr.ops import cache_unshared_kv_torch, cache_unshared_kv\n"
            "submod = sys.modules['vllm_gr.ops.cache_unshared_kv']\n"
            "assert callable(cache_unshared_kv)\n"
            "assert callable(cache_unshared_kv_torch)\n"
            "assert cache_unshared_kv is submod.cache_unshared_kv\n"
            "assert cache_unshared_kv_torch is submod.cache_unshared_kv_torch\n",
        ),
        (
            "cache_unshared_kv_then_cache_unshared_kv_torch",
            "import sys\n"
            "from vllm_gr.ops import cache_unshared_kv, cache_unshared_kv_torch\n"
            "submod = sys.modules['vllm_gr.ops.cache_unshared_kv']\n"
            "assert callable(cache_unshared_kv)\n"
            "assert callable(cache_unshared_kv_torch)\n"
            "assert cache_unshared_kv is submod.cache_unshared_kv\n"
            "assert cache_unshared_kv_torch is submod.cache_unshared_kv_torch\n",
        ),
        (
            "direct_import_cache_unshared_kv_submodule_first",
            "import sys\n"
            "import vllm_gr.ops.cache_unshared_kv\n"
            "import vllm_gr.ops as ops\n"
            "from vllm_gr.ops import cache_unshared_kv, cache_unshared_kv_torch\n"
            "submod = sys.modules['vllm_gr.ops.cache_unshared_kv']\n"
            "assert callable(cache_unshared_kv)\n"
            "assert callable(ops.cache_unshared_kv)\n"
            "assert cache_unshared_kv is submod.cache_unshared_kv\n"
            "assert cache_unshared_kv_torch is submod.cache_unshared_kv_torch\n",
        ),
        (
            "from_cache_unshared_kv_submodule_first",
            "import sys\n"
            "from vllm_gr.ops.cache_unshared_kv import cache_unshared_kv_torch\n"
            "from vllm_gr.ops import cache_unshared_kv\n"
            "submod = sys.modules['vllm_gr.ops.cache_unshared_kv']\n"
            "assert callable(cache_unshared_kv)\n"
            "assert callable(cache_unshared_kv_torch)\n"
            "assert cache_unshared_kv is submod.cache_unshared_kv\n",
        ),
        (
            "preserve_explicit_override_on_sibling_rec_topk_load",
            "import vllm_gr.ops as ops\n"
            "replacement = lambda *a, **kw: 'custom'\n"
            "ops.rec_constrained_topk = replacement\n"
            "sibling = ops.rec_constrained_topk_torch\n"
            "assert callable(sibling)\n"
            "assert ops.rec_constrained_topk is replacement\n",
        ),
        (
            "preserve_explicit_override_on_sibling_cache_kv_load",
            "import vllm_gr.ops as ops\n"
            "replacement = lambda *a, **kw: 'custom'\n"
            "ops.cache_unshared_kv = replacement\n"
            "sibling = ops.cache_unshared_kv_torch\n"
            "assert callable(sibling)\n"
            "assert ops.cache_unshared_kv is replacement\n",
        ),
        (
            "preserve_explicit_override_on_direct_submodule_import",
            "import vllm_gr.ops as ops\n"
            "replacement = lambda *a, **kw: 'custom'\n"
            "ops.rec_constrained_topk = replacement\n"
            "import vllm_gr.ops.rec_constrained_topk\n"
            "assert ops.rec_constrained_topk is replacement\n"
            "assert callable(ops.rec_constrained_topk_torch)\n",
        ),
    )
    for label, script in cases:
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=REPO_ROOT,
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 0, f"{label} failed:\n{result.stderr}"


def test_bundle_and_contract_imports_stay_hardware_free_in_subprocess() -> None:
    code = """
import sys
import vllm_gr.ops
import vllm_gr.ops.contracts
import vllm_gr.ops.cuda
import vllm_gr.platforms
import vllm_gr.platforms.npu.ops

for mod in ("torch", "torch_npu", "triton", "vllm", "vllm_ascend", "custom_ops_lib"):
    assert mod not in sys.modules, mod

assert vllm_gr.platforms.GROpsBundle is vllm_gr.ops.contracts.GROpsBundle
assert vllm_gr.platforms.OpsBundleProvider is vllm_gr.ops.contracts.OpsBundleProvider
assert vllm_gr.ops.cuda.CudaOpsBundle().backend_id == "cuda"
assert vllm_gr.platforms.npu.ops.NpuOpsBundle().backend_id == "ascend"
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


@contextmanager
def _import_cuda_module_for_cpu_test(
    module_name: str,
    *,
    extra_modules: tuple[str, ...] = (),
) -> Iterator[ModuleType]:
    """Import a CUDA Triton op module on CPU-only hosts without leaking stub modules."""
    stubbed = False
    try:
        import_module("triton")
    except ImportError:
        stubbed = True

    if not stubbed:
        yield import_module(module_name)
        return

    tracked = ("triton", "triton.language", module_name, *extra_modules)
    saved = {name: sys.modules.get(name) for name in tracked}
    cuda_pkg = sys.modules.get("vllm_gr.ops.cuda")
    attr_names = [
        name.rsplit(".", 1)[-1]
        for name in (module_name, *extra_modules)
        if name.startswith("vllm_gr.ops.cuda.")
    ]
    saved_attrs = {
        attr: (
            cuda_pkg.__dict__[attr] if cuda_pkg is not None and attr in cuda_pkg.__dict__ else None
        )
        for attr in attr_names
    }
    had_attrs = {attr: (cuda_pkg is not None and attr in cuda_pkg.__dict__) for attr in attr_names}

    triton_mod: Any = ModuleType("triton")
    tl_mod: Any = ModuleType("triton.language")

    def _jit(fn: Any = None, **_kwargs: Any) -> Any:
        if fn is not None:
            return fn
        return lambda inner: inner

    triton_mod.jit = _jit
    triton_mod.cdiv = lambda a, b: (a + b - 1) // b
    triton_mod.next_power_of_2 = lambda n: 1 << (n - 1).bit_length()
    triton_mod.language = tl_mod
    tl_mod.constexpr = Any

    sys.modules["triton"] = triton_mod
    sys.modules["triton.language"] = tl_mod
    for name in (module_name, *extra_modules):
        sys.modules.pop(name, None)
    try:
        yield import_module(module_name)
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev
        cuda_pkg_after = sys.modules.get("vllm_gr.ops.cuda")
        if cuda_pkg_after is not None:
            for attr in attr_names:
                if had_attrs[attr]:
                    cuda_pkg_after.__dict__[attr] = saved_attrs[attr]
                else:
                    cuda_pkg_after.__dict__.pop(attr, None)


def test_cuda_beam_search_group_preserves_survivor_count_semantics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.ops.onerec_decode import UnsupportedSurvivorCountError

    class _CudaMetaTensor:
        def __init__(self, shape: tuple[int, ...], dtype: torch.dtype) -> None:
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.device = torch.device("cuda", 0)
            self.is_cuda = True

        def is_contiguous(self) -> bool:
            return True

    beam_width = 8
    candidate_width = 4
    batch_size = 2
    max_steps = 3
    log_probs = _CudaMetaTensor((batch_size * beam_width, 1), torch.float32)
    top_tokens = _CudaMetaTensor((batch_size * beam_width, candidate_width), torch.int32)
    top_probs = _CudaMetaTensor((batch_size * beam_width, candidate_width), torch.float32)
    sequence = _CudaMetaTensor((batch_size, beam_width, max_steps), torch.int32)
    valid_mask = _CudaMetaTensor((batch_size * beam_width, candidate_width), torch.bool)

    seen_calls: list[tuple[int, Any]] = []
    sentinel = ("tok", "par", "scr", "pref", "seq")

    def _fake_beam_search_group_cuda(
        cumulative_logprobs: Any,
        tokens: Any,
        probs: Any,
        seq: Any,
        current_step: int,
        passed_candidate_width: int,
        candidate_valid_mask: Any = None,
    ) -> Any:
        del cumulative_logprobs, tokens, probs, seq, current_step
        assert passed_candidate_width == candidate_width
        seen_calls.append((passed_candidate_width, candidate_valid_mask))
        return sentinel

    with _import_cuda_module_for_cpu_test(
        "vllm_gr.ops.cuda.beam_selection",
        extra_modules=("vllm_gr.ops.cuda.topk_sort_key",),
    ) as beam_selection_mod:
        monkeypatch.setattr(
            beam_selection_mod, "beam_search_group_cuda", _fake_beam_search_group_cuda
        )

        bundle = CudaOpsBundle()

        # W=8, K=4, top_k=8 (survivor count == beam_width): accepted and forwards K=4.
        out = bundle.beam_step.beam_search_group(
            log_probs, top_tokens, top_probs, sequence, 1, beam_width
        )
        assert out is sentinel
        assert seen_calls == [(candidate_width, None)]

        # W=8, K=4, top_k=8 with candidate_valid_mask: validated and forwards K=4 + mask.
        out_masked = bundle.beam_step.beam_search_group(
            log_probs, top_tokens, top_probs, sequence, 1, beam_width, valid_mask
        )
        assert out_masked is sentinel
        assert seen_calls == [(candidate_width, None), (candidate_width, valid_mask)]

        # W=8, K=4, top_k=4 (narrower survivor count != beam_width): rejected before dispatch.
        with pytest.raises(UnsupportedSurvivorCountError):
            bundle.beam_step.beam_search_group(
                log_probs, top_tokens, top_probs, sequence, 1, candidate_width
            )
        with pytest.raises(UnsupportedSurvivorCountError):
            bundle.beam_step.beam_search_group(
                log_probs, top_tokens, top_probs, sequence, 1, candidate_width, valid_mask
            )
        with pytest.raises(TypeError, match="top_k must be an int"):
            bundle.beam_step.beam_search_group(
                log_probs, top_tokens, top_probs, sequence, 1, True, valid_mask
            )
        with pytest.raises(ValueError, match="top_k must be positive"):
            bundle.beam_step.beam_search_group(
                log_probs, top_tokens, top_probs, sequence, 1, 0, valid_mask
            )
        assert len(seen_calls) == 2


def test_cuda_select_unshared_kv_completes_fallback_when_fast_path_declines() -> None:
    bundle = CudaOpsBundle()
    beam_index = torch.tensor([2, 0, 3, 1], dtype=torch.int32)
    slot = 1
    decode_step = 1
    num_layers, max_batch, beam_width, num_heads, max_steps, head_dim = 2, 2, 4, 2, 3, 4

    def _make_caches() -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        keys = [
            torch.arange(
                layer * 1000,
                layer * 1000 + max_batch * beam_width * num_heads * max_steps * head_dim,
                dtype=torch.float32,
            ).reshape(max_batch, beam_width, num_heads, max_steps, head_dim)
            for layer in range(num_layers)
        ]
        values = [k + 0.5 for k in keys]
        return keys, values

    with _import_cuda_module_for_cpu_test("vllm_gr.ops.cuda.beam_kv_reorder") as reorder_cuda_mod:
        # Case 1: Real select_unshared_kv_fused declines 4-byte float32 caches -> fallback reorders.
        key_caches, value_caches = _make_caches()
        orig_keys = [t.clone() for t in key_caches]
        orig_values = [t.clone() for t in value_caches]
        aux_key = torch.empty((num_layers, beam_width, num_heads, max_steps, head_dim))
        aux_value = torch.empty((num_layers, beam_width, num_heads, max_steps, head_dim))
        assert (
            reorder_cuda_mod.select_unshared_kv_fused(
                beam_index, slot, key_caches, value_caches, decode_step, aux_key, aux_value
            )
            is False
        )

        ret = bundle.beam_step.select_unshared_kv(
            beam_index, slot, key_caches, value_caches, decode_step, aux_key, aux_value
        )
        assert ret is None
        for layer in range(num_layers):
            expected_k = orig_keys[layer][slot, beam_index, :, : decode_step + 1, :]
            expected_v = orig_values[layer][slot, beam_index, :, : decode_step + 1, :]
            assert torch.equal(key_caches[layer][slot, :, :, : decode_step + 1, :], expected_k)
            assert torch.equal(value_caches[layer][slot, :, :, : decode_step + 1, :], expected_v)
            # Future step and sibling slot remain untouched.
            assert torch.equal(
                key_caches[layer][slot, :, :, decode_step + 1 :, :],
                orig_keys[layer][slot, :, :, decode_step + 1 :, :],
            )
            assert torch.equal(key_caches[layer][0], orig_keys[layer][0])

        # Case 2: Incompatible aux shapes never reach select_unshared_kv_fused and fall back safely.
        incompatible_aux_shapes = (
            (num_layers + 1, beam_width, num_heads, max_steps, head_dim),  # wrong layers
            (num_layers, beam_width, num_heads - 1, max_steps, head_dim),  # wrong head count
            (num_layers, beam_width, num_heads, decode_step, head_dim),  # insufficient steps
            (num_layers, beam_width, num_heads, max_steps, head_dim // 2),  # wrong head dim
            (num_layers, beam_width // 2, num_heads, max_steps, head_dim),  # insufficient beams
        )
        for bad_shape in incompatible_aux_shapes:
            kc_bad, vc_bad = _make_caches()
            bad_aux_k = torch.empty(bad_shape, dtype=torch.float32)
            bad_aux_v = torch.empty(bad_shape, dtype=torch.float32)
            with mock.patch.object(
                reorder_cuda_mod, "select_unshared_kv_fused", return_value=True
            ) as fast_bad:
                assert (
                    bundle.beam_step.select_unshared_kv(
                        beam_index, slot, kc_bad, vc_bad, decode_step, bad_aux_k, bad_aux_v
                    )
                    is None
                )
            fast_bad.assert_not_called()
            for layer in range(num_layers):
                assert torch.equal(kc_bad[layer], key_caches[layer])
                assert torch.equal(vc_bad[layer], value_caches[layer])

        # Case 2b: Aliased / shared / expanded scratch buffers never corrupt data or launch fused.
        # Shared aux_key is aux_value (reproduces value copy clobbering staged keys if unchecked).
        kc_shared, vc_shared = _make_caches()
        shared_aux = torch.empty((num_layers, beam_width, num_heads, max_steps, head_dim))
        with mock.patch.object(
            reorder_cuda_mod, "select_unshared_kv_fused", return_value=True
        ) as fast_shared:
            assert (
                bundle.beam_step.select_unshared_kv(
                    beam_index, slot, kc_shared, vc_shared, decode_step, shared_aux, shared_aux
                )
                is None
            )
        fast_shared.assert_not_called()
        for layer in range(num_layers):
            assert torch.equal(kc_shared[layer], key_caches[layer])
            assert torch.equal(vc_shared[layer], value_caches[layer])

        # Partially overlapping scratch slices from one allocation.
        kc_overlap, vc_overlap = _make_caches()
        overlap_backing = torch.empty((num_layers + 1, beam_width, num_heads, max_steps, head_dim))
        with mock.patch.object(
            reorder_cuda_mod, "select_unshared_kv_fused", return_value=True
        ) as fast_overlap:
            assert (
                bundle.beam_step.select_unshared_kv(
                    beam_index,
                    slot,
                    kc_overlap,
                    vc_overlap,
                    decode_step,
                    overlap_backing[:num_layers],
                    overlap_backing[1 : num_layers + 1],
                )
                is None
            )
        fast_overlap.assert_not_called()
        for layer in range(num_layers):
            assert torch.equal(kc_overlap[layer], key_caches[layer])
            assert torch.equal(vc_overlap[layer], value_caches[layer])

        # Scratch aliasing a KV cache tensor directly (single-layer cache slice).
        kc_alias = [key_caches[0].clone()]
        vc_alias = [value_caches[0].clone()]
        orig_k_alias = kc_alias[0].clone()
        orig_v_alias = vc_alias[0].clone()
        alias_aux_k = kc_alias[0][slot : slot + 1]
        disjoint_aux_v = torch.empty((1, beam_width, num_heads, max_steps, head_dim))
        with mock.patch.object(
            reorder_cuda_mod, "select_unshared_kv_fused", return_value=True
        ) as fast_alias:
            assert (
                bundle.beam_step.select_unshared_kv(
                    beam_index, slot, kc_alias, vc_alias, decode_step, alias_aux_k, disjoint_aux_v
                )
                is None
            )
        fast_alias.assert_not_called()
        assert torch.equal(
            kc_alias[0][slot, :, :, : decode_step + 1, :],
            orig_k_alias[slot, beam_index, :, : decode_step + 1, :],
        )
        assert torch.equal(
            vc_alias[0][slot, :, :, : decode_step + 1, :],
            orig_v_alias[slot, beam_index, :, : decode_step + 1, :],
        )

        # Expanded scratch views (zero stride on layer or beam axis) fall back cleanly.
        kc_exp, vc_exp = _make_caches()
        exp_aux_k = torch.empty((1, beam_width, num_heads, max_steps, head_dim)).expand(
            num_layers, -1, -1, -1, -1
        )
        exp_aux_v = torch.empty((num_layers, 1, num_heads, max_steps, head_dim)).expand(
            -1, beam_width, -1, -1, -1
        )
        with mock.patch.object(
            reorder_cuda_mod, "select_unshared_kv_fused", return_value=True
        ) as fast_exp:
            assert (
                bundle.beam_step.select_unshared_kv(
                    beam_index, slot, kc_exp, vc_exp, decode_step, exp_aux_k, exp_aux_v
                )
                is None
            )
        fast_exp.assert_not_called()
        for layer in range(num_layers):
            assert torch.equal(kc_exp[layer], key_caches[layer])
            assert torch.equal(vc_exp[layer], value_caches[layer])

        # Disjoint halves of one allocation remain eligible for the fast path (no false positive).
        disjoint_backing = torch.empty((2, num_layers, beam_width, num_heads, max_steps, head_dim))
        with (
            mock.patch.object(
                reorder_cuda_mod, "select_unshared_kv_fused", return_value=True
            ) as fast_disjoint,
            mock.patch("vllm_gr.v1.beam.reorder.select_unshared_kv") as ref_disjoint,
        ):
            assert (
                bundle.beam_step.select_unshared_kv(
                    beam_index,
                    slot,
                    key_caches,
                    value_caches,
                    decode_step,
                    disjoint_backing[0],
                    disjoint_backing[1],
                )
                is None
            )
        fast_disjoint.assert_called_once()
        ref_disjoint.assert_not_called()

        # Case 2c: Scratch aliasing beam_index or pool pointer tables falls back cleanly
        # without clobbering parent indices or launching fused.
        kc_bi, vc_bi = _make_caches()
        aux_k_backing = torch.empty(
            (num_layers, beam_width, num_heads, max_steps, head_dim), dtype=torch.float32
        )
        aliased_beam_index = aux_k_backing.view(torch.int32).reshape(-1)[:beam_width]
        aliased_beam_index.copy_(beam_index)
        disjoint_aux_v_bi = torch.empty(
            (num_layers, beam_width, num_heads, max_steps, head_dim), dtype=torch.float32
        )
        with mock.patch.object(
            reorder_cuda_mod, "select_unshared_kv_fused", return_value=True
        ) as fast_bi:
            assert (
                bundle.beam_step.select_unshared_kv(
                    aliased_beam_index,
                    slot,
                    kc_bi,
                    vc_bi,
                    decode_step,
                    aux_k_backing,
                    disjoint_aux_v_bi,
                )
                is None
            )
        fast_bi.assert_not_called()
        assert torch.equal(aliased_beam_index, beam_index)
        for layer in range(num_layers):
            assert torch.equal(kc_bi[layer], key_caches[layer])
            assert torch.equal(vc_bi[layer], value_caches[layer])

        kc_ptr, vc_ptr = _make_caches()
        aux_k_ptr = torch.empty(
            (num_layers, beam_width, num_heads, max_steps, head_dim), dtype=torch.float32
        )
        aux_v_ptr = torch.empty(
            (num_layers, beam_width, num_heads, max_steps, head_dim), dtype=torch.float32
        )
        aliased_ptrs = aux_k_ptr.view(torch.int64).reshape(-1)[:num_layers]
        with mock.patch.object(
            reorder_cuda_mod, "select_unshared_kv_fused", return_value=True
        ) as fast_ptr:
            assert (
                bundle.beam_step.select_unshared_kv(
                    beam_index,
                    slot,
                    kc_ptr,
                    vc_ptr,
                    decode_step,
                    aux_k_ptr,
                    aux_v_ptr,
                    pool_key_ptrs=aliased_ptrs,
                    pool_value_ptrs=torch.zeros((num_layers,), dtype=torch.int64),
                )
                is None
            )
        fast_ptr.assert_not_called()
        for layer in range(num_layers):
            assert torch.equal(kc_ptr[layer], key_caches[layer])
            assert torch.equal(vc_ptr[layer], value_caches[layer])

        # Overlapping pool_key_ptrs and pool_value_ptrs bypasses fused dispatch cleanly.
        kc_same_ptr, vc_same_ptr = _make_caches()
        same_ptrs = torch.zeros((num_layers,), dtype=torch.int64)
        with mock.patch.object(
            reorder_cuda_mod, "select_unshared_kv_fused", return_value=True
        ) as fast_same_ptr:
            assert (
                bundle.beam_step.select_unshared_kv(
                    beam_index,
                    slot,
                    kc_same_ptr,
                    vc_same_ptr,
                    decode_step,
                    aux_k_ptr,
                    aux_v_ptr,
                    pool_key_ptrs=same_ptrs,
                    pool_value_ptrs=same_ptrs,
                )
                is None
            )
        fast_same_ptr.assert_not_called()
        for layer in range(num_layers):
            assert torch.equal(kc_same_ptr[layer], key_caches[layer])
            assert torch.equal(vc_same_ptr[layer], value_caches[layer])

        # Separate pointer tables carrying duplicate/stale addresses bypass fused dispatch.
        kc_dup_ptr, vc_dup_ptr = _make_caches()
        k_addr_table = torch.tensor([t.data_ptr() for t in kc_dup_ptr], dtype=torch.int64)
        dup_v_addr_table = k_addr_table.clone()
        with mock.patch.object(
            reorder_cuda_mod, "select_unshared_kv_fused", return_value=True
        ) as fast_dup_ptr:
            assert (
                bundle.beam_step.select_unshared_kv(
                    beam_index,
                    slot,
                    kc_dup_ptr,
                    vc_dup_ptr,
                    decode_step,
                    aux_k_ptr,
                    aux_v_ptr,
                    pool_key_ptrs=k_addr_table,
                    pool_value_ptrs=dup_v_addr_table,
                )
                is None
            )
        fast_dup_ptr.assert_not_called()
        for layer in range(num_layers):
            assert torch.equal(kc_dup_ptr[layer], key_caches[layer])
            assert torch.equal(vc_dup_ptr[layer], value_caches[layer])

        # Matching disjoint pointer tables remain eligible for fused dispatch.
        valid_k_ptrs = torch.tensor([t.data_ptr() for t in kc_dup_ptr], dtype=torch.int64)
        valid_v_ptrs = torch.tensor([t.data_ptr() for t in vc_dup_ptr], dtype=torch.int64)
        with (
            mock.patch.object(
                reorder_cuda_mod, "select_unshared_kv_fused", return_value=True
            ) as fast_valid_ptr,
            mock.patch("vllm_gr.v1.beam.reorder.select_unshared_kv") as ref_valid_ptr,
        ):
            assert (
                bundle.beam_step.select_unshared_kv(
                    beam_index,
                    slot,
                    kc_dup_ptr,
                    vc_dup_ptr,
                    decode_step,
                    aux_k_ptr,
                    aux_v_ptr,
                    pool_key_ptrs=valid_k_ptrs,
                    pool_value_ptrs=valid_v_ptrs,
                )
                is None
            )
        fast_valid_ptr.assert_called_once()
        ref_valid_ptr.assert_not_called()

        # Non-contiguous or negated-view pointer tables / indices bypass fused dispatch cleanly.
        kc_nc_ptr, vc_nc_ptr = _make_caches()
        noncontig_k_ptrs = torch.tensor(
            [kc_nc_ptr[0].data_ptr(), 0, kc_nc_ptr[1].data_ptr(), 0], dtype=torch.int64
        )[::2]
        valid_nc_v_ptrs = torch.tensor([t.data_ptr() for t in vc_nc_ptr], dtype=torch.int64)
        with mock.patch.object(
            reorder_cuda_mod, "select_unshared_kv_fused", return_value=True
        ) as fast_nc_ptr:
            assert (
                bundle.beam_step.select_unshared_kv(
                    beam_index,
                    slot,
                    kc_nc_ptr,
                    vc_nc_ptr,
                    decode_step,
                    aux_k_ptr,
                    aux_v_ptr,
                    pool_key_ptrs=noncontig_k_ptrs,
                    pool_value_ptrs=valid_nc_v_ptrs,
                    validate_layout=False,
                )
                is None
            )
            neg_beam_index = torch._neg_view(-beam_index)
            kc_neg, vc_neg = _make_caches()
            assert (
                bundle.beam_step.select_unshared_kv(
                    neg_beam_index,
                    slot,
                    kc_neg,
                    vc_neg,
                    decode_step,
                    aux_k_ptr,
                    aux_v_ptr,
                )
                is None
            )
        fast_nc_ptr.assert_not_called()
        for layer in range(num_layers):
            assert torch.equal(kc_nc_ptr[layer], key_caches[layer])
            assert torch.equal(kc_neg[layer], key_caches[layer])

        # Case 2d: Valid int64, shrinking-beam, and disjoint interleaved KV cache views work
        # bit-exact (including large W=512 unbind(3) beyond interval enumeration caps).
        kc_shrink, vc_shrink = _make_caches()
        orig_shrink_k = [t.clone() for t in kc_shrink]
        orig_shrink_v = [t.clone() for t in vc_shrink]
        shrink_parents = torch.tensor([3], dtype=torch.int64)
        assert (
            bundle.beam_step.select_unshared_kv(
                shrink_parents, slot, kc_shrink, vc_shrink, decode_step
            )
            is None
        )
        for layer in range(num_layers):
            assert torch.equal(
                kc_shrink[layer][slot, :1, :, : decode_step + 1, :],
                orig_shrink_k[layer][slot, shrink_parents, :, : decode_step + 1, :],
            )
            assert torch.equal(
                vc_shrink[layer][slot, :1, :, : decode_step + 1, :],
                orig_shrink_v[layer][slot, shrink_parents, :, : decode_step + 1, :],
            )
            assert torch.equal(kc_shrink[layer][0], orig_shrink_k[layer][0])

        packed_kv = torch.arange(128, dtype=torch.float32).reshape(2, 2, 4, 1, 2, 4)
        packed_k, packed_v = packed_kv.unbind(1)
        orig_packed_k = packed_k.clone()
        orig_packed_v = packed_v.clone()
        assert (
            bundle.beam_step.select_unshared_kv(
                torch.tensor([3], dtype=torch.int32), 1, [packed_k], [packed_v], 1
            )
            is None
        )
        assert torch.equal(packed_k[1, :1, :, :2, :], orig_packed_k[1, [3], :, :2, :])
        assert torch.equal(packed_v[1, :1, :, :2, :], orig_packed_v[1, [3], :, :2, :])
        assert torch.equal(packed_k[0], orig_packed_k[0])
        assert torch.equal(packed_v[0], orig_packed_v[0])

        # Large disjoint interleaved layout (W=512, >2048 outer intervals) proven via stride GCD.
        wide_packed = torch.zeros((2, 512, 8, 2, 2, 64), dtype=torch.float16)
        wide_packed[1, 3, :, 0, 0, :] = 7.0
        wide_packed[1, 3, :, 1, 0, :] = 9.0
        wide_k, wide_v = wide_packed.unbind(3)
        orig_wide_slot0_k = wide_k[0].clone()
        orig_wide_slot0_v = wide_v[0].clone()
        assert (
            bundle.beam_step.select_unshared_kv(
                torch.tensor([3], dtype=torch.int32), 1, [wide_k], [wide_v], 0
            )
            is None
        )
        assert bool((wide_k[1, 0, :, 0, :] == 7.0).all())
        assert bool((wide_v[1, 0, :, 0, :] == 9.0).all())
        assert torch.equal(wide_k[0], orig_wide_slot0_k)
        assert torch.equal(wide_v[0], orig_wide_slot0_v)

        # Capacity-sliced packed K/V views at W=256 and W=512 (>2048 intervals, non-contiguous
        # head stride) proven disjoint via multi-level stride-GCD congruence.
        for sliced_width in (256, 512):
            sliced_packed = torch.zeros((2, sliced_width, 2, 8, 3, 64), dtype=torch.float16)
            sliced_packed[1, 3, 0, :, 0, :] = 5.0
            sliced_packed[1, 3, 1, :, 0, :] = 6.0
            sliced_packed[1, :, :, :, 2, :] = 11.0  # unused future capacity slice
            sliced_k, sliced_v = sliced_packed[:, :, :, :, :2, :].unbind(2)
            orig_sliced_slot0_k = sliced_k[0].clone()
            orig_sliced_slot0_v = sliced_v[0].clone()
            orig_future = sliced_packed[1, :, :, :, 2, :].clone()
            assert (
                bundle.beam_step.select_unshared_kv(
                    torch.tensor([3], dtype=torch.int32), 1, [sliced_k], [sliced_v], 0
                )
                is None
            )
            assert bool((sliced_k[1, 0, :, 0, :] == 5.0).all())
            assert bool((sliced_v[1, 0, :, 0, :] == 6.0).all())
            assert torch.equal(sliced_k[0], orig_sliced_slot0_k)
            assert torch.equal(sliced_v[0], orig_sliced_slot0_v)
            assert torch.equal(sliced_packed[1, :, :, :, 2, :], orig_future)

        # Differently-strided K/V tensors bypass fused dispatch even with validate_layout=False.
        kc_diff_stride, vc_diff_stride = _make_caches()
        vc_strided_backing = torch.empty(
            (max_batch, beam_width, num_heads, max_steps + 1, head_dim), dtype=torch.float32
        )
        vc_strided_backing[:, :, :, :max_steps, :].copy_(vc_diff_stride[0])
        vc_diff_stride[0] = vc_strided_backing[:, :, :, :max_steps, :]
        with mock.patch.object(
            reorder_cuda_mod, "select_unshared_kv_fused", return_value=True
        ) as fast_diff_stride:
            assert (
                bundle.beam_step.select_unshared_kv(
                    beam_index,
                    slot,
                    kc_diff_stride,
                    vc_diff_stride,
                    decode_step,
                    aux_k_ptr,
                    aux_v_ptr,
                    validate_layout=False,
                )
                is None
            )
        fast_diff_stride.assert_not_called()
        for layer in range(num_layers):
            assert torch.equal(kc_diff_stride[layer], key_caches[layer])
            assert torch.equal(vc_diff_stride[layer], value_caches[layer])

        # Case 3: aux_key/aux_value omitted -> reference reorder completes cleanly.
        key_caches_3, value_caches_3 = _make_caches()
        assert (
            bundle.beam_step.select_unshared_kv(
                beam_index, slot, key_caches_3, value_caches_3, decode_step
            )
            is None
        )
        for layer in range(num_layers):
            assert torch.equal(key_caches_3[layer], key_caches[layer])

        # Case 4: Fast path accepted -> returns None without invoking reference fallback.
        with (
            mock.patch.object(
                reorder_cuda_mod, "select_unshared_kv_fused", return_value=True
            ) as fast,
            mock.patch("vllm_gr.v1.beam.reorder.select_unshared_kv") as ref_reorder,
        ):
            assert (
                bundle.beam_step.select_unshared_kv(
                    beam_index,
                    slot,
                    key_caches_3,
                    value_caches_3,
                    decode_step,
                    aux_key,
                    aux_value,
                )
                is None
            )
        fast.assert_called_once()
        ref_reorder.assert_not_called()

        # Case 5: Validation rejects invalid indices, unsupported dtypes, out-of-range parent
        # values (including heterogeneous layer widths), internally overlapping destination caches,
        # aliased caches, and shape mismatches before dispatching or mutating any layer.
        with mock.patch.object(
            reorder_cuda_mod, "select_unshared_kv_fused", return_value=True
        ) as fast_err:
            with pytest.raises(ValueError, match="match in length"):
                bundle.beam_step.select_unshared_kv(
                    beam_index, slot, key_caches[:1], value_caches, 0
                )
            with pytest.raises(ValueError, match="aux_key and aux_value"):
                bundle.beam_step.select_unshared_kv(
                    beam_index, slot, key_caches, value_caches, 0, aux_key=aux_key
                )
            with pytest.raises(ValueError, match="slot"):
                bundle.beam_step.select_unshared_kv(beam_index, -1, key_caches, value_caches, 0)
            with pytest.raises(ValueError, match="out of range for max_batch"):
                bundle.beam_step.select_unshared_kv(
                    beam_index, max_batch, key_caches, value_caches, 0, aux_key, aux_value
                )
            with pytest.raises(ValueError, match="decode_step"):
                bundle.beam_step.select_unshared_kv(beam_index, slot, key_caches, value_caches, -1)
            with pytest.raises(ValueError, match="out of range for max_steps"):
                bundle.beam_step.select_unshared_kv(
                    beam_index, slot, key_caches, value_caches, max_steps, aux_key, aux_value
                )
            with pytest.raises(ValueError, match="exceeds cache beam_width"):
                bundle.beam_step.select_unshared_kv(
                    torch.arange(beam_width + 1, dtype=torch.int32),
                    slot,
                    key_caches,
                    value_caches,
                    0,
                    aux_key,
                    aux_value,
                )
            for bad_dtype in (torch.uint8, torch.int8, torch.int16, torch.bool, torch.float32):
                with pytest.raises(TypeError, match="torch.int32 or torch.int64"):
                    bundle.beam_step.select_unshared_kv(
                        torch.tensor([0, 1], dtype=bad_dtype),
                        slot,
                        key_caches,
                        value_caches,
                        0,
                        aux_key,
                        aux_value,
                    )
            for bad_parents in (
                torch.tensor([-1], dtype=torch.int32),
                torch.tensor([beam_width], dtype=torch.int32),
            ):
                with pytest.raises(ValueError, match="beam_index values must lie in"):
                    bundle.beam_step.select_unshared_kv(
                        bad_parents, slot, key_caches, value_caches, 0, aux_key, aux_value
                    )

            # Heterogeneous layer widths: layer 0 must NOT be mutated if layer 1 rejects parent.
            het_k0 = key_caches[0].clone()
            het_v0 = value_caches[0].clone()
            het_k1 = torch.zeros((max_batch, 2, num_heads, max_steps, head_dim))
            het_v1 = torch.zeros((max_batch, 2, num_heads, max_steps, head_dim))
            het_k0_orig = het_k0.clone()
            with pytest.raises(ValueError, match="beam_index values must lie in \\[0, 2\\)"):
                bundle.beam_step.select_unshared_kv(
                    torch.tensor([2, 0], dtype=torch.int32),
                    slot,
                    [het_k0, het_k1],
                    [het_v0, het_v1],
                    decode_step,
                )
            assert torch.equal(het_k0, het_k0_orig)

            # Internally overlapping destination cache (expanded across batch slots) is rejected
            # without mutating sibling slot 0.
            exp_slot_backing = torch.arange(
                beam_width * num_heads * max_steps * head_dim, dtype=torch.float32
            ).reshape(1, beam_width, num_heads, max_steps, head_dim)
            exp_slot_orig = exp_slot_backing.clone()
            exp_k = exp_slot_backing.expand(max_batch, -1, -1, -1, -1)
            disjoint_v = torch.zeros((max_batch, beam_width, num_heads, max_steps, head_dim))
            with pytest.raises(ValueError, match="internal storage overlap"):
                bundle.beam_step.select_unshared_kv(
                    beam_index, slot, [exp_k], [disjoint_v], decode_step
                )
            assert torch.equal(exp_slot_backing, exp_slot_orig)

            # Pairwise overlapping destination caches (including active-slot overlap with another
            # cache's inactive sibling slot) and beam_index aliasing a cache are rejected.
            with pytest.raises(ValueError, match="must not alias each other"):
                bundle.beam_step.select_unshared_kv(
                    beam_index, slot, [key_caches[0]], [key_caches[0]], decode_step
                )
            shared_slots = torch.zeros((3, 2, 1, 2, 64), dtype=torch.float16)
            shared_slots[:, 1] = 1
            sibling_k, sibling_v = shared_slots[:2], shared_slots[1:]
            sibling_v0_orig = sibling_v[0].clone()
            with pytest.raises(ValueError, match="must not alias each other"):
                bundle.beam_step.select_unshared_kv(
                    torch.tensor([1, 0], dtype=torch.int32), 1, [sibling_k], [sibling_v], 0
                )
            assert torch.equal(sibling_v[0], sibling_v0_orig)
            cache_aliased_bi = key_caches[0].view(torch.int32).reshape(-1)[:beam_width]
            with pytest.raises(ValueError, match="must not alias destination KV caches"):
                bundle.beam_step.select_unshared_kv(
                    cache_aliased_bi, slot, [key_caches[0]], [value_caches[0]], decode_step
                )

            # CUDA graph capture is rejected before any mutation or fused dispatch (even with
            # invalid parents or missing pointer tables).
            cuda_ns = getattr(torch, "cuda", None)
            if cuda_ns is not None and hasattr(cuda_ns, "is_current_stream_capturing"):
                cap_k = key_caches[0].clone()
                cap_v = value_caches[0].clone()
                cap_k_orig = cap_k.clone()
                with (
                    mock.patch.object(cuda_ns, "is_current_stream_capturing", return_value=True),
                    pytest.raises(RuntimeError, match="cannot run during CUDA graph capture"),
                ):
                    bundle.beam_step.select_unshared_kv(
                        torch.tensor([-1], dtype=torch.int32),
                        slot,
                        [cap_k],
                        [cap_v],
                        decode_step,
                        aux_key[:1],
                        aux_value[:1],
                    )
                assert torch.equal(cap_k, cap_k_orig)
        fast_err.assert_not_called()


def test_ops_package_torch_op_registration_lifecycle_in_subprocess() -> None:
    cases = (
        (
            "platform_first_then_torch_then_vllm_gr_ops_registers_automatically",
            "import sys\n"
            "import vllm_gr.platforms\n"
            "assert 'vllm_gr.ops' not in sys.modules\n"
            "assert 'torch' not in sys.modules\n"
            "assert 'GROpsBundle' in dir(vllm_gr.platforms)\n"
            "assert 'OpsBundleProvider' in dir(vllm_gr.platforms)\n"
            "import torch\n"
            "import vllm_gr.ops\n"
            "for op_name in ('beam_search_group', 'beam_search_rec_final_select', 'select_unshared_kv'):\n"
            "    assert hasattr(torch.ops.vllm_gr, op_name), op_name\n",
        ),
        (
            "torch_before_vllm_gr_ops_registers_automatically",
            "import sys\n"
            "import torch\n"
            "before = set(sys.modules)\n"
            "import vllm_gr.ops\n"
            "loaded = set(sys.modules) - before\n"
            "for op_name in ('beam_search_group', 'beam_search_rec_final_select', 'select_unshared_kv'):\n"
            "    assert hasattr(torch.ops.vllm_gr, op_name), op_name\n"
            "for mod in ('torch_npu', 'triton', 'vllm', 'vllm_ascend', 'custom_ops_lib',\n"
            "            'vllm_gr.ops.cuda', 'vllm_gr.platforms.npu.ops'):\n"
            "    assert mod not in loaded, mod\n",
        ),
        (
            "concurrent_torch_create_module_and_ops_import_registers_automatically",
            "import importlib.abc\n"
            "import importlib.util\n"
            "import sys\n"
            "import threading\n"
            "started = threading.Event()\n"
            "ops_done = threading.Event()\n"
            "orig_spec = importlib.util.find_spec('torch')\n"
            "assert orig_spec is not None and orig_spec.loader is not None\n"
            "orig_loader = orig_spec.loader\n"
            "\n"
            "class _PauseCreateTorchLoader(importlib.abc.Loader):\n"
            "    def __getattr__(self, name):\n"
            "        return getattr(orig_loader, name)\n"
            "    def create_module(self, spec):\n"
            "        started.set()\n"
            "        assert ops_done.wait(timeout=30), 'timed out waiting for vllm_gr.ops import'\n"
            "        create = getattr(orig_loader, 'create_module', None)\n"
            "        return create(spec) if callable(create) else None\n"
            "    def exec_module(self, module):\n"
            "        module.__loader__ = orig_loader\n"
            "        module.__spec__.loader = orig_loader\n"
            "        orig_loader.exec_module(module)\n"
            "\n"
            "class _PauseCreateTorchFinder(importlib.abc.MetaPathFinder):\n"
            "    def __init__(self):\n"
            "        self.used = False\n"
            "    def find_spec(self, fullname, path=None, target=None):\n"
            "        if fullname != 'torch' or self.used:\n"
            "            return None\n"
            "        self.used = True\n"
            "        orig_spec.loader = _PauseCreateTorchLoader()\n"
            "        return orig_spec\n"
            "\n"
            "sys.meta_path.insert(0, _PauseCreateTorchFinder())\n"
            "errors = []\n"
            "def _import_torch():\n"
            "    try:\n"
            "        import torch\n"
            "    except BaseException as exc:\n"
            "        errors.append(exc)\n"
            "def _import_ops():\n"
            "    try:\n"
            "        assert started.wait(timeout=30), 'timed out waiting for torch create_module'\n"
            "        import vllm_gr.ops\n"
            "    except BaseException as exc:\n"
            "        errors.append(exc)\n"
            "    finally:\n"
            "        ops_done.set()\n"
            "t1 = threading.Thread(target=_import_torch)\n"
            "t2 = threading.Thread(target=_import_ops)\n"
            "t1.start(); t2.start()\n"
            "t1.join(timeout=60); t2.join(timeout=60)\n"
            "assert not errors, errors\n"
            "import torch\n"
            "for op_name in ('beam_search_group', 'beam_search_rec_final_select', 'select_unshared_kv'):\n"
            "    assert hasattr(torch.ops.vllm_gr, op_name), op_name\n"
            "assert not any(type(f).__name__ == '_DeferredTorchOpsFinder' for f in sys.meta_path)\n",
        ),
        (
            "concurrent_torch_and_ops_import_registers_automatically",
            "import importlib.abc\n"
            "import importlib.util\n"
            "import sys\n"
            "import threading\n"
            "started = threading.Event()\n"
            "ops_done = threading.Event()\n"
            "orig_spec = importlib.util.find_spec('torch')\n"
            "assert orig_spec is not None and orig_spec.loader is not None\n"
            "orig_loader = orig_spec.loader\n"
            "\n"
            "class _PauseTorchLoader(importlib.abc.Loader):\n"
            "    def __getattr__(self, name):\n"
            "        return getattr(orig_loader, name)\n"
            "    def create_module(self, spec):\n"
            "        create = getattr(orig_loader, 'create_module', None)\n"
            "        return create(spec) if callable(create) else None\n"
            "    def exec_module(self, module):\n"
            "        started.set()\n"
            "        assert ops_done.wait(timeout=30), 'timed out waiting for vllm_gr.ops import'\n"
            "        module.__loader__ = orig_loader\n"
            "        module.__spec__.loader = orig_loader\n"
            "        orig_loader.exec_module(module)\n"
            "\n"
            "class _PauseTorchFinder(importlib.abc.MetaPathFinder):\n"
            "    def __init__(self):\n"
            "        self.used = False\n"
            "    def find_spec(self, fullname, path=None, target=None):\n"
            "        if fullname != 'torch' or self.used:\n"
            "            return None\n"
            "        self.used = True\n"
            "        orig_spec.loader = _PauseTorchLoader()\n"
            "        return orig_spec\n"
            "\n"
            "sys.meta_path.insert(0, _PauseTorchFinder())\n"
            "errors = []\n"
            "def _import_torch():\n"
            "    try:\n"
            "        import torch\n"
            "    except BaseException as exc:\n"
            "        errors.append(exc)\n"
            "def _import_ops():\n"
            "    try:\n"
            "        assert started.wait(timeout=30), 'timed out waiting for torch start'\n"
            "        import vllm_gr.ops\n"
            "    except BaseException as exc:\n"
            "        errors.append(exc)\n"
            "    finally:\n"
            "        ops_done.set()\n"
            "t1 = threading.Thread(target=_import_torch)\n"
            "t2 = threading.Thread(target=_import_ops)\n"
            "t1.start(); t2.start()\n"
            "t1.join(timeout=60); t2.join(timeout=60)\n"
            "assert not errors, errors\n"
            "import torch\n"
            "for op_name in ('beam_search_group', 'beam_search_rec_final_select', 'select_unshared_kv'):\n"
            "    assert hasattr(torch.ops.vllm_gr, op_name), op_name\n"
            "assert not any(type(f).__name__ == '_DeferredTorchOpsFinder' for f in sys.meta_path)\n",
        ),
        (
            "ops_before_torch_cached_import_registers_automatically",
            "import importlib.util\n"
            "import sys\n"
            "import vllm_gr.ops\n"
            "assert 'torch' not in sys.modules\n"
            "assert importlib.util.find_spec('torch') is not None\n"
            "assert 'torch' not in sys.modules\n"
            "import torch\n"
            "import vllm_gr.ops\n"
            "for op_name in ('beam_search_group', 'beam_search_rec_final_select', 'select_unshared_kv'):\n"
            "    assert hasattr(torch.ops.vllm_gr, op_name), op_name\n"
            "assert not any(type(f).__name__ == '_DeferredTorchOpsFinder' for f in sys.meta_path)\n"
            "assert type(torch.__loader__).__name__ != '_TorchRegistrationLoader'\n",
        ),
        (
            "hardware_free_import_then_explicit_register_torch_ops",
            "import sys\n"
            "import vllm_gr.ops\n"
            "assert 'torch' not in sys.modules\n"
            "import torch\n"
            "vllm_gr.ops.register_torch_ops()\n"
            "vllm_gr.ops.register_torch_ops()\n"
            "for op_name in ('beam_search_group', 'beam_search_rec_final_select', 'select_unshared_kv'):\n"
            "    assert hasattr(torch.ops.vllm_gr, op_name), op_name\n"
            "log_probs = torch.zeros((2, 1), dtype=torch.float32)\n"
            "top_tokens = torch.tensor([[10, 11], [20, 21]], dtype=torch.int32)\n"
            "top_probs = torch.tensor([[-0.1, -0.2], [-0.3, -0.4]], dtype=torch.float32)\n"
            "sequence = torch.zeros((1, 2, 3), dtype=torch.int32)\n"
            "out = torch.ops.vllm_gr.beam_search_group(log_probs, top_tokens, top_probs, sequence, 0, 2)\n"
            "assert len(out) == 5\n",
        ),
        (
            "torch_before_direct_onerec_decode_import",
            "import torch\n"
            "import vllm_gr.ops.onerec_decode\n"
            "for op_name in ('beam_search_group', 'beam_search_rec_final_select', 'select_unshared_kv'):\n"
            "    assert hasattr(torch.ops.vllm_gr, op_name), op_name\n",
        ),
        (
            "stub_torch_without_library_does_not_crash_ops_import",
            "import sys\n"
            "from types import ModuleType\n"
            "sys.modules['torch'] = ModuleType('torch')\n"
            "import vllm_gr.ops\n"
            "assert 'vllm_gr.ops.onerec_decode' not in sys.modules\n",
        ),
    )
    for label, script in cases:
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=REPO_ROOT,
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 0, f"{label} failed:\n{result.stderr}"


def test_npu_beam_selection_compacts_history_and_guards_candidate_width(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.platforms.npu.ops import xllm as npu_xllm

    group_seen: list[tuple[tuple[int, ...], bool, int, int]] = []
    final_seen: list[tuple[tuple[int, ...], bool, int, int]] = []

    def _spy_group(
        log_probs: torch.Tensor,
        top_tokens: torch.Tensor,
        top_probs: torch.Tensor,
        sequence: torch.Tensor,
        current_step: int,
        top_k: int,
    ) -> tuple[torch.Tensor, ...]:
        assert log_probs.is_contiguous()
        assert top_tokens.is_contiguous()
        assert top_probs.is_contiguous()
        group_seen.append((tuple(sequence.shape), sequence.is_contiguous(), current_step, top_k))
        return (top_tokens, top_tokens, top_probs, top_tokens, sequence)

    def _spy_final(
        log_probs: torch.Tensor,
        top_tokens: torch.Tensor,
        top_probs: torch.Tensor,
        sequence: torch.Tensor,
        current_step: int,
        result_width: int,
    ) -> tuple[torch.Tensor, ...]:
        assert log_probs.is_contiguous()
        assert top_tokens.is_contiguous()
        assert top_probs.is_contiguous()
        final_seen.append(
            (tuple(sequence.shape), sequence.is_contiguous(), current_step, result_width)
        )
        return (top_tokens, top_tokens, top_probs, sequence)

    fake_custom_ops = SimpleNamespace(
        beam_search_group=_spy_group,
        beam_search_rec_final_select=_spy_final,
    )
    monkeypatch.setattr(npu_xllm, "custom_ops", lambda: fake_custom_ops)

    bundle = NpuOpsBundle()

    # Over-allocated [2, 8, 3] history and non-contiguous [2, 8, 2] slice at current_step=1
    # must arrive at xLLM as compact, contiguous [2, 8, 2].
    batch, width = 2, 8
    lp8 = torch.zeros((batch * width, 1), dtype=torch.float32)
    tok8 = torch.arange(batch * width * width, dtype=torch.int32).reshape(batch * width, width)
    prob8 = torch.zeros((batch * width, width), dtype=torch.float32)
    seq_over = torch.arange(batch * width * 3, dtype=torch.int32).reshape(batch, width, 3)
    seq_noncontig = seq_over[:, :, :2]
    assert not seq_noncontig.is_contiguous()

    bundle.beam_step.beam_search_group(lp8, tok8, prob8, seq_over, 1, width)
    bundle.beam_step.beam_search_group(lp8, tok8, prob8, seq_noncontig, 1, width)
    assert group_seen == [
        ((2, 8, 2), True, 1, 8),
        ((2, 8, 2), True, 1, 8),
    ]

    # W=8, K=4 (candidate_width != beam_width) must NOT enter fixed-width xLLM; falls back to Torch.
    tok4 = torch.arange(batch * width * 4, dtype=torch.int32).reshape(batch * width, 4)
    prob4 = torch.linspace(-0.1, -1.0, batch * width * 4, dtype=torch.float32).reshape(
        batch * width, 4
    )
    out_k4 = bundle.beam_step.beam_search_group(lp8, tok4, prob4, seq_over, 1, width)
    assert len(out_k4) == 5
    assert tuple(out_k4[4].shape) == (2, 8, 2)
    assert len(group_seen) == 2  # custom_ops was not called for K != W

    # Final select: compacts over-allocated [2, 32, 3] and non-contiguous [2, 32, 2] to contiguous.
    w32 = 32
    lp32 = torch.zeros((batch * w32, 1), dtype=torch.float32)
    tok32 = torch.zeros((batch * w32, w32), dtype=torch.int32)
    prob32 = torch.zeros((batch * w32, w32), dtype=torch.float32)
    seq32_over = torch.zeros((batch, w32, 3), dtype=torch.int32)
    seq32_noncontig = seq32_over[:, :, :2]
    assert not seq32_noncontig.is_contiguous()

    bundle.beam_step.beam_search_rec_final_select(lp32, tok32, prob32, seq32_over, 1, w32)
    bundle.beam_step.beam_search_rec_final_select(lp32, tok32, prob32, seq32_noncontig, 1, w32)
    assert final_seen == [
        ((2, 32, 2), True, 1, 32),
        ((2, 32, 2), True, 1, 32),
    ]

    # Final select supports aligned unequal candidate widths (K % 8 == 0, K <= 2 * result_width)
    # with compact contiguous history while rejecting unaligned candidate widths (e.g. K=4).
    for w_case, k_case, r_case in ((64, 128, 128), (16, 64, 64), (64, 32, 64)):
        lp_c = torch.zeros((batch * w_case, 1), dtype=torch.float32)
        tok_c = torch.zeros((batch * w_case, k_case), dtype=torch.int32)
        prob_c = torch.zeros((batch * w_case, k_case), dtype=torch.float32)
        seq_c = torch.zeros((batch, w_case, 3), dtype=torch.int32)
        bundle.beam_step.beam_search_rec_final_select(lp_c, tok_c, prob_c, seq_c, 1, r_case)
    assert final_seen == [
        ((2, 32, 2), True, 1, 32),
        ((2, 32, 2), True, 1, 32),
        ((2, 64, 2), True, 1, 128),
        ((2, 16, 2), True, 1, 64),
        ((2, 64, 2), True, 1, 64),
    ]

    with pytest.raises(ValueError, match="multiple of 8"):
        bundle.beam_step.beam_search_rec_final_select(lp8, tok4, prob4, seq_over, 1, 32)
    assert len(final_seen) == 5


def test_npu_constraint_rec_constrained_topk_widens_bf16_and_resolves_degrees(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.platforms.npu.ops import xllm as npu_xllm

    seen_calls: list[tuple[torch.dtype, int, int, int]] = []

    def _fake_rec_topk(
        logits: torch.Tensor,
        _sequence_group: torch.Tensor,
        _first_token_ids: torch.Tensor,
        _prefix1_offsets: torch.Tensor,
        _prefix1_values: torch.Tensor,
        _prefix1_pair_keys: torch.Tensor,
        _prefix2_value_offsets: torch.Tensor,
        _prefix2_values: torch.Tensor,
        _temperatures: torch.Tensor,
        current_step: int,
        _top_k: int,
        max_prefix1_degree: int,
        max_prefix2_degree: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        seen_calls.append((logits.dtype, current_step, max_prefix1_degree, max_prefix2_degree))
        return torch.zeros((1, 2), dtype=torch.int32), torch.zeros((1, 2), dtype=torch.float32)

    monkeypatch.setattr(
        npu_xllm,
        "require_ops",
        lambda *_names: SimpleNamespace(rec_constrained_topk=_fake_rec_topk),
    )

    bundle = NpuOpsBundle()
    seq_group = torch.zeros((1, 1, 2), dtype=torch.int32)
    first_ids = torch.zeros((4,), dtype=torch.int32)
    p1_offsets = torch.tensor([0, 2, 7, 8], dtype=torch.int32)  # max degree = 5
    p1_values = torch.zeros((8,), dtype=torch.int32)
    p1_pair_keys = torch.zeros((2,), dtype=torch.int64)
    p2_offsets = torch.tensor([0, 3, 12], dtype=torch.int32)  # max degree = 9
    p2_values = torch.zeros((12,), dtype=torch.int32)
    temps = torch.tensor([1.0], dtype=torch.float32)

    # Step 1: BF16 widens to FP32 and max_prefix1_degree=0 resolves to 5.
    bundle.constraint.rec_constrained_topk(
        torch.zeros((1, 16), dtype=torch.bfloat16),
        seq_group,
        first_ids,
        p1_offsets,
        p1_values,
        p1_pair_keys,
        p2_offsets,
        p2_values,
        temps,
        current_step=1,
        top_k=2,
    )
    # Step 2: FP16 stays FP16 and max_prefix2_degree=0 resolves to 9.
    bundle.constraint.rec_constrained_topk(
        torch.zeros((1, 16), dtype=torch.float16),
        seq_group,
        first_ids,
        p1_offsets,
        p1_values,
        p1_pair_keys,
        p2_offsets,
        p2_values,
        temps,
        current_step=2,
        top_k=2,
    )
    assert seen_calls == [
        (torch.float32, 1, 5, 0),
        (torch.float16, 2, 0, 9),
    ]

    # Undersized, negative, or bool degree bounds fail fast with zero native dispatch.
    with pytest.raises(ValueError, match="max_prefix1_degree"):
        bundle.constraint.rec_constrained_topk(
            torch.zeros((1, 16), dtype=torch.float32),
            seq_group,
            first_ids,
            p1_offsets,
            p1_values,
            p1_pair_keys,
            p2_offsets,
            p2_values,
            temps,
            current_step=1,
            top_k=2,
            max_prefix1_degree=4,
        )
    with pytest.raises(ValueError, match="max_prefix2_degree"):
        bundle.constraint.rec_constrained_topk(
            torch.zeros((1, 16), dtype=torch.float32),
            seq_group,
            first_ids,
            p1_offsets,
            p1_values,
            p1_pair_keys,
            p2_offsets,
            p2_values,
            temps,
            current_step=2,
            top_k=2,
            max_prefix2_degree=-1,
        )
    assert len(seen_calls) == 2
