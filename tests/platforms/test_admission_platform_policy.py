# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Admission uses the selected provider or its transported capability snapshot."""

import importlib.util
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

import vllm_gr.platforms.musa as musa
from tests.helpers.ascend_platform import AscendGRPlatform
from tests.helpers.cuda_platform import CudaGRPlatform
from tests.helpers.rocm_platform import RocmGRPlatform
from vllm_gr import platforms
from vllm_gr.platforms.errors import UnsupportedBackendError
from vllm_gr.platforms.interface import GRPlatform
from vllm_gr.v1.beam.admission import (
    BeamLimits,
    GRDeviceRequestError,
    beam_limits,
    request_has_exclusions,
    validate_gr_device_config,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


class VendorPlatform(GRPlatform):  # type: ignore[misc]
    device_type = "cuda"
    canonical_constraint_backend = "platform"
    supports_dynamic_width = False

    def get_beam_limits(self, config: Any) -> Any:
        return replace(super().get_beam_limits(config), max_decode_rows=23)


@pytest.mark.parametrize("placement", [None, "cuda", "npu", "privateuseone"])  # type: ignore[misc]
def test_local_limits_follow_selected_provider_instead_of_device_name(
    monkeypatch: pytest.MonkeyPatch, placement: str | None
) -> None:
    platform = VendorPlatform()
    monkeypatch.setattr(platforms, "get_current_gr_platform", lambda: platform)
    config = SimpleNamespace(additional_config={}, device_config=SimpleNamespace(device=placement))
    actual = beam_limits(config)
    assert actual == platform.get_beam_limits(config)
    assert actual.max_decode_rows == 23
    assert actual.constraint_backend == "platform"
    assert not actual.supports_dynamic_width


def test_remote_snapshot_is_authoritative_without_a_local_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable() -> None:
        raise AssertionError("remote frontend must not discover a local hardware provider")

    expected = VendorPlatform().get_beam_limits(SimpleNamespace())
    config = SimpleNamespace(
        additional_config={"vllm_gr_limits": json.loads(json.dumps(asdict(expected)))},
        device_config=SimpleNamespace(device="npu"),
    )
    monkeypatch.setattr(platforms, "get_current_gr_platform", unavailable)
    assert beam_limits(config) == expected


@pytest.mark.parametrize("placement", [None, "cuda"])  # type: ignore[misc]
def test_missing_provider_does_not_grant_cuda_capabilities(
    monkeypatch: pytest.MonkeyPatch, placement: str | None
) -> None:
    def unavailable() -> None:
        raise UnsupportedBackendError("no selected integration")

    monkeypatch.setattr(platforms, "get_current_gr_platform", unavailable)
    config = SimpleNamespace(device_config=SimpleNamespace(device=placement))
    with pytest.raises(UnsupportedBackendError, match="no selected integration"):
        beam_limits(config)


def _snapshot_config(supports: bool) -> SimpleNamespace:
    limits = replace(
        VendorPlatform().get_beam_limits(SimpleNamespace()), supports_sid_exclusions=supports
    )
    return SimpleNamespace(
        additional_config={"vllm_gr_limits": json.loads(json.dumps(asdict(limits)))},
        device_config=SimpleNamespace(device="cuda"),
    )


def _request(excluded_sids: Any) -> SimpleNamespace:
    items = (SimpleNamespace(excluded_sids=None), SimpleNamespace(excluded_sids=excluded_sids))
    return SimpleNamespace(
        items=items,
        beam_params=SimpleNamespace(dynamic_beam_widths=None, beam_width=2, max_tokens=3),
        output_options=SimpleNamespace(num_return_sequences=2),
    )


def test_excluded_sids_refused_unless_the_platform_supports_them() -> None:
    listed = _request(np.array([[1, 2, 3]], dtype=np.int32))
    assert request_has_exclusions(listed)
    with pytest.raises(
        GRDeviceRequestError, match="excluded_sids is not supported on this platform"
    ):
        validate_gr_device_config(_snapshot_config(False), listed)
    validate_gr_device_config(_snapshot_config(True), listed)
    # No list: nothing is checked, whatever the platform reports.
    assert not request_has_exclusions(_request(None))
    validate_gr_device_config(_snapshot_config(False), _request(None))


def test_sid_exclusions_capability_is_a_bool_in_the_limits_snapshot() -> None:
    limits = VendorPlatform().get_beam_limits(SimpleNamespace())
    assert BeamLimits(**json.loads(json.dumps(asdict(limits)))) == limits
    with pytest.raises(ValueError, match="Invalid Beam admission capabilities"):
        replace(limits, supports_sid_exclusions="yes")


def test_no_platform_supports_sid_exclusions_yet(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.platforms.npu.gr_platform import AscendGRPlatform as NpuGRPlatform

    native = ModuleType("vllm_musa.platform")
    native.MUSAPlatform = type("MUSAPlatform", (), {})  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm_musa", ModuleType("vllm_musa"))
    monkeypatch.setitem(sys.modules, "vllm_musa.platform", native)
    path = Path(musa.__file__).with_name("platform.py")
    spec = importlib.util.spec_from_file_location("vllm_gr.platforms.musa.platform", path)
    assert spec is not None and spec.loader is not None
    musa_platform = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(musa_platform)
    classes = (
        GRPlatform,
        CudaGRPlatform,
        RocmGRPlatform,
        AscendGRPlatform,
        NpuGRPlatform,
        musa_platform.MUSAPlatform,
    )
    assert [cls.supports_sid_exclusions for cls in classes] == [False] * len(classes)
