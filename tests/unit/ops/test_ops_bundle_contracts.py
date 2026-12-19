# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CPU-only unit tests for GROpsBundle contracts, bundles, SSOT, and import guards."""

from __future__ import annotations

import ast
import subprocess
import sys
from argparse import Namespace
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest import mock

import pytest
import torch

from tests.helpers.ascend_platform import AscendGRPlatform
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
from vllm_gr.ops.npu import NpuOpsBundle
from vllm_gr.platforms import interface as platform_interface
from vllm_gr.platforms import probe_ops_report, resolve_ops_bundle
from vllm_gr.platforms.interface import GRPlatform, UnspecifiedGRPlatform
from vllm_gr.platforms.npu.gr_platform import AscendGRPlatform as NativeAscendGRPlatform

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
    native_npu_platform = NativeAscendGRPlatform()

    assert isinstance(cuda_platform, OpsBundleProvider)
    assert isinstance(npu_platform, OpsBundleProvider)
    assert isinstance(native_npu_platform, OpsBundleProvider)

    cuda_bundle = cuda_platform.get_ops_bundle()
    npu_bundle = npu_platform.get_ops_bundle()
    native_npu_bundle = native_npu_platform.get_ops_bundle()

    assert isinstance(cuda_bundle, CudaOpsBundle)
    assert isinstance(npu_bundle, NpuOpsBundle)
    assert isinstance(native_npu_bundle, NpuOpsBundle)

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
    available_xllm_ops = {
        "cache_unshared_kv",
        "x_attention",
        "select_unshared_kv",
        "beam_search_group",
        "beam_search_rec_final_select",
    }
    fake_modules: dict[str, Any] = {
        "torch_npu": fake_torch_npu,
        "triton._C.libtriton.ascend": SimpleNamespace(),
        "vllm_gr.ops.npu.beam_ops": SimpleNamespace(
            is_available=lambda: True,
            cache_unshared_kv=_noop,
            select_unshared_kv=_noop,
            beam_search_group=_noop,
            beam_search_rec_final_select=_noop,
        ),
        "vllm_gr.ops.npu._xllm_loader": SimpleNamespace(
            has_op=lambda name: name in available_xllm_ops
        ),
        "vllm_gr.ops.npu.rec_constrained_topk": SimpleNamespace(is_available=lambda: True),
        "vllm_gr.ops.npu.candidate_topk": SimpleNamespace(select_npu_candidates=_noop),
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
    # must not advertise supports_beam_step even if beam_ops.is_available() is True.
    available_xllm_ops.discard("beam_search_group")
    available_xllm_ops.discard("beam_search_rec_final_select")
    report_partial_beam = NpuOpsBundle().probe()
    assert report_partial_beam.available is True
    assert report_partial_beam.capabilities.supports_beam_step is False
    assert "beam_search_group" in report_partial_beam.details["beam_ops"]
    assert "beam_search_rec_final_select" in report_partial_beam.details["beam_ops"]
    available_xllm_ops.update({"beam_search_group", "beam_search_rec_final_select"})

    # Without candidate_topk, unconstrained_topk capability is False.
    saved_candidate_topk = fake_modules.pop("vllm_gr.ops.npu.candidate_topk")
    report_no_candidate_topk = NpuOpsBundle().probe()
    assert report_no_candidate_topk.available is True
    assert report_no_candidate_topk.capabilities.supports_unconstrained_topk is False
    assert report_no_candidate_topk.details["candidate_topk"].startswith("unavailable")
    fake_modules["vllm_gr.ops.npu.candidate_topk"] = saved_candidate_topk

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
    from vllm_gr.ops.npu import bundle as npu_bundle_mod

    candidate_topk_tree = ast.parse(
        (REPO_ROOT / "vllm_gr" / "ops" / "npu" / "candidate_topk.py").read_text(encoding="utf-8")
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
        lambda name: fake_mod if name == "vllm_gr.ops.npu.candidate_topk" else None,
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
    cascade_tree = ast.parse(
        (
            REPO_ROOT / "vllm_gr" / "v1" / "attention" / "backends" / "ascend" / "cascade.py"
        ).read_text(encoding="utf-8")
    )
    decode_defs = [
        node
        for node in cascade_tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "decode"
    ]
    assert len(decode_defs) == 1
    decode_params = [arg.arg for arg in decode_defs[0].args.args]
    assert decode_params == [
        "query",
        "key",
        "value",
        "paged_kv",
        "suffix_k",
        "suffix_v",
        "metadata",
        "scale",
        "output",
    ]

    bundle = NpuOpsBundle()
    assert bundle.capabilities.supports_beam_attn is False
    assert bundle.beam_attn.is_available() is False

    with pytest.raises(NotImplementedError, match="reshape_and_cache"):
        bundle.beam_attn.reshape_and_cache()
    with pytest.raises(NotImplementedError, match="prefill_attention"):
        bundle.beam_attn.prefill_attention()

    # Exercise the real legacy cascade.decode with only torch_npu doubled.
    fia_calls: list[dict[str, Any]] = []

    def _fake_fia_v2(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del key, value
        fia_calls.append(kwargs)
        fill = 1.0 if "block_table" in kwargs else 3.0
        lse = torch.zeros((query.shape[0], query.shape[1], 1), dtype=torch.float32)
        return torch.full_like(query, fill), lse

    fake_torch_npu = ModuleType("torch_npu")
    vars(fake_torch_npu)["npu_fused_infer_attention_score_v2"] = _fake_fia_v2
    cascade_mod_name = "vllm_gr.v1.attention.backends.ascend.cascade"
    ascend_pkg_name = "vllm_gr.v1.attention.backends.ascend"
    sentinel = object()
    prior_cascade_mod = sys.modules.get(cascade_mod_name)
    prior_ascend_pkg = sys.modules.get(ascend_pkg_name)
    prior_cascade_attr = (
        getattr(prior_ascend_pkg, "cascade", sentinel) if prior_ascend_pkg is not None else sentinel
    )
    monkeypatch.setitem(sys.modules, "torch_npu", fake_torch_npu)
    sys.modules.pop(cascade_mod_name, None)
    if prior_ascend_pkg is not None and hasattr(prior_ascend_pkg, "cascade"):
        delattr(prior_ascend_pkg, "cascade")

    query = torch.ones((2, 2, 4), dtype=torch.float32)
    key = torch.full((2, 1, 4), 2.0, dtype=torch.float32)
    value = torch.full((2, 1, 4), 3.0, dtype=torch.float32)
    paged_kv = (
        torch.zeros((2, 4, 1, 4), dtype=torch.float32),
        torch.zeros((2, 4, 1, 4), dtype=torch.float32),
    )
    suffix_k = torch.zeros((1, 2, 1, 3, 4), dtype=torch.float32)
    suffix_v = torch.zeros((1, 2, 1, 3, 4), dtype=torch.float32)
    metadata = SimpleNamespace(
        decode_step=0,
        block_table=torch.zeros((1, 1), dtype=torch.int32),
        prefix_lens_cpu=[4],
    )
    output = torch.zeros_like(query)

    try:
        merged = bundle.beam_attn.cascade_attention(
            query, key, value, paged_kv, suffix_k, suffix_v, metadata, 0.5, output
        )
    finally:
        if prior_cascade_mod is None:
            sys.modules.pop(cascade_mod_name, None)
        else:
            sys.modules[cascade_mod_name] = prior_cascade_mod
        ascend_pkg = sys.modules.get(ascend_pkg_name)
        if ascend_pkg is not None:
            if prior_cascade_attr is sentinel:
                if hasattr(ascend_pkg, "cascade"):
                    delattr(ascend_pkg, "cascade")
            else:
                setattr(ascend_pkg, "cascade", prior_cascade_attr)

    assert merged is output
    assert len(fia_calls) == 2
    assert torch.allclose(suffix_k[:, :, :, 0, :], key.reshape(1, 2, 1, 4))
    assert torch.allclose(suffix_v[:, :, :, 0, :], value.reshape(1, 2, 1, 4))
    assert torch.allclose(output, torch.full_like(query, 2.0))

    # Native Ascend V2 routes decode attention to XAttention rather than cascade.
    native_exec = NativeAscendGRPlatform().get_attention_execution()
    assert native_exec.__name__ == "vllm_gr.platforms.npu.ops.xattention"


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

        def select_unshared_kv(self, *args: Any, **kwargs: Any) -> str:
            return "mock-select"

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
        "vllm_gr.constraints",
        "vllm_gr.ops.npu.beam_ops",
        "vllm_gr.ops.npu.candidate_topk",
        "vllm_gr.ops.npu.rec_constrained_topk",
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

    npu_bundle_src = (REPO_ROOT / "vllm_gr" / "ops" / "npu" / "bundle.py").read_text(
        encoding="utf-8"
    )
    assert "beam_attn_npu" not in npu_bundle_src
    assert "vllm_gr.ops.npu.unconstrained_topk" not in npu_bundle_src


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
