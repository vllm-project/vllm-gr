# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Contracts for the built-in ROCm GR platform (host-only; no AMD hardware needed)."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.helpers.native_platform import native_platform
from tests.helpers.paths import REPO_ROOT
from tests.helpers.rocm_platform import RocmGRPlatform
from vllm_gr.platforms import compat

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_rocm_probe_matches_only_the_native_rocm_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    import vllm.platforms

    from vllm_gr.platforms import cuda_platform_plugin, rocm_platform_plugin

    path = "vllm_gr.platforms.rocm.platform.RocmGRPlatform"
    monkeypatch.setattr(vllm.platforms, "current_platform", native_platform("ROCM", "cuda"))
    assert rocm_platform_plugin() == path
    assert cuda_platform_plugin() is None
    monkeypatch.setattr(vllm.platforms, "current_platform", native_platform("CUDA", "cuda"))
    assert rocm_platform_plugin() is None
    assert cuda_platform_plugin() is not None


def test_rocm_probe_ignores_platforms_without_is_rocm(monkeypatch: pytest.MonkeyPatch) -> None:
    import vllm.platforms

    from vllm_gr.platforms import rocm_platform_plugin

    monkeypatch.setattr(
        vllm.platforms,
        "current_platform",
        SimpleNamespace(device_type="cuda", is_cuda=lambda: True),
    )
    assert rocm_platform_plugin() is None


def test_rocm_is_a_builtin_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    import vllm.platforms

    from vllm_gr.platforms import get_current_gr_platform

    monkeypatch.setattr(vllm.platforms, "current_platform", native_platform("ROCM", "cuda"))
    selected = get_current_gr_platform()
    assert type(selected) is RocmGRPlatform
    assert selected.backend_id == "rocm"


def test_rocm_reuses_the_cuda_worker_and_constraints() -> None:
    from vllm_gr.platforms.cuda.platform import CudaGRPlatform

    rocm = RocmGRPlatform()
    assert rocm.get_gr_worker_cls() == CudaGRPlatform().get_gr_worker_cls()
    assert rocm.canonical_constraint_backend == "cuda"


def test_rocm_declares_its_beam_attention() -> None:
    from vllm.utils.import_utils import resolve_obj_by_qualname

    from vllm_gr.platforms.cuda.platform import CudaGRPlatform
    from vllm_gr.v1.attention.backends.cuda.beam_attn import CudaBeamAttentionBackend

    rocm = RocmGRPlatform()
    assert rocm.get_attention_execution().__name__ == "vllm_gr.platforms.rocm.attention"
    backend = resolve_obj_by_qualname(RocmGRPlatform.beam_attention_backend_cls)
    assert issubclass(backend, CudaBeamAttentionBackend) and backend is not CudaBeamAttentionBackend
    assert CudaGRPlatform.beam_attention_backend_cls != RocmGRPlatform.beam_attention_backend_cls
    assert not rocm.supports_short_suffix_attention
    assert CudaGRPlatform().supports_short_suffix_attention


def _config(*, v2: bool, beam_width: int | None = 128) -> Any:
    from vllm_gr.config import GRConfig

    config = SimpleNamespace(
        additional_config={},
        use_v2_model_runner=v2,
        compilation_config=None,
    )
    GRConfig(beam_max_width=beam_width).write_to_vllm_config(config)
    return config


def test_rocm_requires_model_runner_v2() -> None:
    rocm = RocmGRPlatform()
    assert rocm.default_use_v2_model_runner is True
    rocm.check_and_update_gr_config(_config(v2=True))
    with pytest.raises(ValueError, match="requires ModelRunner V2"):
        rocm.check_and_update_gr_config(_config(v2=False))


@pytest.mark.parametrize(
    ("installed", "accepted"),
    [
        ("0.30.0rc2+rocm101", True),
        ("0.30.0", True),
        ("0.30.0rc1", False),
        ("0.29.0", False),
        ("0.30.1", False),
    ],
)  # type: ignore[misc]
def test_rocm_environment_check_accepts_rc2_and_release(
    monkeypatch: pytest.MonkeyPatch, installed: str, accepted: bool
) -> None:
    monkeypatch.setattr(compat, "installed_version", lambda name: installed)
    platform = RocmGRPlatform()
    if accepted:
        assert platform.check_environment() == {"vllm": installed, "platform": "rocm"}
    else:
        with pytest.raises(RuntimeError, match="Unsupported vllm version"):
            platform.check_environment()


def test_shared_attention_code_has_no_rocm_branches() -> None:
    """ROCm differences belong to the ROCm platform package, not to shared GPU code."""
    shared = [
        *Path(REPO_ROOT, "vllm_gr/v1/attention/backends").glob("**/*.py"),
        Path(REPO_ROOT, "vllm_gr/v1/worker/gr_context.py"),
        Path(REPO_ROOT, "vllm_gr/utils/accelerator.py"),
    ]
    markers = ("is_rocm", "platforms.rocm", "rocm_flash_attn")
    offenders = [
        path.name
        for path in shared
        if any(marker in path.read_text(encoding="utf-8") for marker in markers)
    ]
    assert offenders == []
