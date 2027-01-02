# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Admission uses the selected provider or its transported capability snapshot."""

import json
from contextlib import nullcontext
from dataclasses import asdict, replace
from functools import partial
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from msgspec.structs import replace as replace_struct

from tests.helpers.beam_requests import make_batch_request
from vllm_gr import platforms
from vllm_gr.platforms.errors import GRDeviceRequestError, UnsupportedBackendError
from vllm_gr.platforms.interface import GRPlatform
from vllm_gr.v1.beam.admission import (
    BeamLimits,
    beam_limits,
    validate_beam_width_options,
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
    assert actual == platform.get_beam_limits(config).resolve_result_width()
    assert actual.max_decode_rows == 23
    assert actual.constraint_backend == "platform"
    assert not actual.supports_dynamic_width
    assert not actual.supports_result_width


def test_legacy_out_of_tree_dynamic_platform_keeps_fixed_result_truncation() -> None:
    class LegacyPlatform(VendorPlatform):
        supports_dynamic_width = True

    limits = beam_limits(SimpleNamespace(), platform=LegacyPlatform())
    assert limits.supports_dynamic_width is True
    assert limits.supports_result_width is True
    config = SimpleNamespace(additional_config={"vllm_gr_limits": asdict(limits)})
    validate_beam_width_options(config, dynamic_widths=False, result_width=True)


def test_remote_snapshot_is_authoritative_without_a_local_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable() -> None:
        raise AssertionError("remote frontend must not discover a local hardware provider")

    expected = beam_limits(SimpleNamespace(), platform=VendorPlatform())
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


@pytest.mark.parametrize(  # type: ignore[misc]
    ("supports_dynamic_width", "supports_result_width", "widths", "result_width", "unsupported"),
    [
        pytest.param(False, False, None, None, None, id="fixed-default"),
        pytest.param(True, False, (4, 3, 2), None, None, id="dynamic-default"),
        pytest.param(True, False, (4, 3, 2), 1, "result_width", id="dynamic-no-truncation"),
        pytest.param(False, True, None, 1, None, id="fixed-truncation"),
        pytest.param(False, True, (4, 3, 2), 1, "dynamic_beam_widths", id="fixed-only"),
        pytest.param(True, True, (4, 3, 2), 1, None, id="dynamic-truncation"),
    ],
)
def test_width_capabilities_are_independent_at_frontend_and_engine(
    monkeypatch: pytest.MonkeyPatch,
    supports_dynamic_width: bool,
    supports_result_width: bool,
    widths: tuple[int, ...] | None,
    result_width: int | None,
    unsupported: str | None,
) -> None:
    platform = VendorPlatform()
    limits = replace(
        platform.get_beam_limits(SimpleNamespace()),
        supports_dynamic_width=supports_dynamic_width,
        supports_result_width=supports_result_width,
    )
    config = SimpleNamespace(additional_config={"vllm_gr_limits": asdict(limits)})
    monkeypatch.setattr(platforms, "get_current_gr_platform", lambda: platform)

    request = make_batch_request()
    params = replace_struct(request.beam_params, dynamic_beam_widths=widths)
    retained_width = params.beam_width if widths is None else widths[-1]
    output_options = replace_struct(
        request.output_options,
        num_return_sequences=retained_width if result_width is None else result_width,
    )
    request = replace_struct(request, beam_params=params, output_options=output_options)
    options = {"dynamic_widths": widths is not None, "result_width": result_width is not None}

    if unsupported is None:
        validate_beam_width_options(config, **options)
        validate_gr_device_config(config, request)
    else:
        with pytest.raises(ValueError, match=f"does not support {unsupported}"):
            validate_beam_width_options(config, **options)
        with pytest.raises(GRDeviceRequestError, match=f"does not support {unsupported}"):
            validate_gr_device_config(config, request)


def _legacy_snapshot() -> dict[str, Any]:
    fields = asdict(VendorPlatform().get_beam_limits(SimpleNamespace()))
    fields.pop("supports_result_width")
    fields["supports_dynamic_width"] = True
    fields["supports_unconstrained"] = True
    return fields


def test_legacy_direct_limits_publish_a_boolean_result_width() -> None:
    fields = _legacy_snapshot()
    limits = BeamLimits(**fields)
    resolved = limits.resolve_result_width()
    snapshot = json.loads(json.dumps(asdict(resolved)))
    assert snapshot["supports_result_width"] is True
    assert BeamLimits(**snapshot) == resolved
    assert (
        BeamLimits(**fields, supports_result_width=False)
        .resolve_result_width()
        .supports_result_width
        is False
    )
    for invalid in (None, 1, "false"):
        with pytest.raises(ValueError, match="Invalid Beam admission capabilities"):
            BeamLimits(**fields, supports_result_width=invalid)


@pytest.mark.parametrize(  # type: ignore[misc]
    "explicit_disable", [False, True], ids=["legacy", "explicit-disable"]
)
def test_legacy_result_width_snapshot_at_frontend_and_core(
    monkeypatch: pytest.MonkeyPatch, explicit_disable: bool
) -> None:
    snapshot = _legacy_snapshot()
    if explicit_disable:
        snapshot["supports_result_width"] = False
    config = _admission_host()
    config.additional_config["vllm_gr_limits"] = json.loads(json.dumps(snapshot))
    monkeypatch.setattr(platforms, "get_current_gr_platform", VendorPlatform)
    _check_result_width_admission(monkeypatch, config, allowed=not explicit_disable)


@pytest.mark.parametrize(  # type: ignore[misc]
    ("policy", "allowed"),
    [
        pytest.param("vendor-replace", True, id="vendor-replace"),
        pytest.param("vendor-disable", False, id="vendor-explicit-disable"),
        pytest.param("cuda-subclass", False, id="cuda-subclass"),
        pytest.param("cuda-enable", True, id="cuda-explicit-enable"),
    ],
)
def test_provider_result_width_survives_engine_args_publication(
    monkeypatch: pytest.MonkeyPatch, policy: str, allowed: bool
) -> None:
    from tests.helpers.cuda_platform import CudaGRPlatform
    from vllm_gr.config import scheduler
    from vllm_gr.engine import arg_utils

    class ReplacingVendor(VendorPlatform):
        supports_unconstrained = True

        def get_beam_limits(self, config: Any) -> BeamLimits:
            return replace(super().get_beam_limits(config), supports_dynamic_width=True)

    class VendorDisablesTruncation(ReplacingVendor):
        supports_result_width = False

    class FixedCuda(CudaGRPlatform):  # type: ignore[misc]
        supports_dynamic_width = False

    class CudaEnablesTruncation(FixedCuda):
        supports_result_width = True

    providers = {
        "vendor-replace": ReplacingVendor,
        "vendor-disable": VendorDisablesTruncation,
        "cuda-subclass": FixedCuda,
        "cuda-enable": CudaEnablesTruncation,
    }
    provider = providers[policy]()
    config = _admission_host()
    args = SimpleNamespace(additional_config=config.additional_config, worker_cls="host-stub")
    monkeypatch.setattr(arg_utils, "get_current_gr_platform", lambda: provider)
    monkeypatch.setattr(platforms, "get_current_gr_platform", lambda: provider)
    monkeypatch.setattr(arg_utils, "origin_create_engine_config", lambda *_args: config)
    monkeypatch.setattr(scheduler, "select_gr_scheduler", Mock())

    config = arg_utils.create_engine_config(args)
    config.additional_config = json.loads(json.dumps(config.additional_config))
    assert config.additional_config["vllm_gr_limits"]["supports_result_width"] is allowed
    _check_result_width_admission(monkeypatch, config, allowed=allowed)


def _admission_host() -> SimpleNamespace:
    return SimpleNamespace(
        additional_config={
            "vllm_gr": {
                "gr": {
                    "beam_width": [4] * 3,
                    "candidate_width": [4] * 3,
                    "constraint_mode": "none",
                }
            },
        },
        model_config=SimpleNamespace(max_model_len=32),
        scheduler_config=SimpleNamespace(async_scheduling=True, max_num_batched_tokens=32),
    )


def _check_result_width_admission(
    monkeypatch: pytest.MonkeyPatch, config: SimpleNamespace, *, allowed: bool
) -> None:
    from vllm_gr.entrypoints.beam_search.exceptions import BeamSearchRequestError
    from vllm_gr.entrypoints.beam_search.input_processor import _create_batch_request
    from vllm_gr.sampling_params import BeamSearchParams
    from vllm_gr.v1.beam.batch_contracts import GRAdmissionError
    from vllm_gr.v1.engine import core as core_module

    native_member = SimpleNamespace(sampling_params=SimpleNamespace(), abort_immediately=False)
    preprocess = Mock(return_value=(native_member,))
    monkeypatch.setattr(core_module, "preprocess_gr_prompt", preprocess)
    admit = Mock(return_value=nullcontext())
    add_request = Mock()
    core: Any = SimpleNamespace(
        vllm_config=config,
        scheduler=SimpleNamespace(gr_trie_count=1, gr_batch_admission=admit),
        _gr_validate_platform_request=Mock(),
        add_request=add_request,
    )
    request = make_batch_request()
    frontend = partial(
        _create_batch_request,
        session_id=request.batch_id,
        engine_requests=(request.items[0].request,),
        params=BeamSearchParams(beam_width=4, max_tokens=3, ignore_eos=True, result_width=1),
        vllm_config=config,
    )
    submit = core_module.GREngineCore.submit_gr_session
    if not allowed:
        with pytest.raises(BeamSearchRequestError, match="does not support result_width"):
            frontend()
        # Direct callers can bypass the frontend, so check Core rejects the same request.
        direct = replace_struct(
            request, output_options=replace_struct(request.output_options, num_return_sequences=1)
        )
        with pytest.raises(GRAdmissionError, match="does not support result_width"):
            submit(core, direct)
        preprocess.assert_not_called()
        admit.assert_not_called()
    else:
        prepared = frontend()
        assert prepared.output_options.num_return_sequences == 1
        submit(core, prepared)
        admit.assert_called_once_with(prepared, (native_member,))
        add_request.assert_called_once_with(native_member)
