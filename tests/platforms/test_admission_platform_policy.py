# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Admission uses the selected provider or its transported capability snapshot."""

import json
from dataclasses import asdict, replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from tests.helpers.cuda_platform import CudaGRPlatform
from tests.helpers.gr_config import table_constraint, worker_config
from tests.helpers.rocm_platform import RocmGRPlatform
from vllm_gr import platforms
from vllm_gr.config import ConstraintConfig, ConstraintMode, GRConfig
from vllm_gr.platforms.errors import UnsupportedBackendError
from vllm_gr.platforms.interface import GRPlatform
from vllm_gr.v1.beam.admission import (
    BeamLimits,
    GRDeviceRequestError,
    beam_limits,
    engine_request_validator,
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
        model_config=SimpleNamespace(get_vocab_size=lambda: 6),
    )


def _request(excluded_sids: Any, max_tokens: int = 3) -> SimpleNamespace:
    items = (SimpleNamespace(excluded_sids=None), SimpleNamespace(excluded_sids=excluded_sids))
    return SimpleNamespace(
        items=items,
        beam_params=SimpleNamespace(dynamic_beam_widths=None, beam_width=2, max_tokens=max_tokens),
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


def _model(vocab: int) -> SimpleNamespace:
    return SimpleNamespace(get_vocab_size=lambda: vocab)


def test_sid_exclusions_are_a_cuda_opt_in() -> None:
    from vllm_gr.platforms.npu.gr_platform import AscendGRPlatform

    classes = (GRPlatform, CudaGRPlatform, RocmGRPlatform, AscendGRPlatform)
    assert [cls for cls in classes if cls.supports_sid_exclusions] == [CudaGRPlatform]
    for enabled in (False, True):
        gr = GRConfig(constraint=table_constraint(), enable_sid_exclusions=enabled)
        config = worker_config(gr, SimpleNamespace(model_config=_model(6)))
        assert CudaGRPlatform().get_beam_limits(config).supports_sid_exclusions is enabled


_ON = {"enable_sid_exclusions": True}
_UNCONSTRAINED = {"constraint": ConstraintConfig(ConstraintMode.NONE)}
_FREE = _ON | _UNCONSTRAINED


def _cuda_config(gr: GRConfig, vocab: int) -> Any:
    """A CUDA worker snapshot, with the limits its EngineCore publishes."""
    config = worker_config(gr, SimpleNamespace(model_config=_model(vocab)))
    limits = CudaGRPlatform().get_beam_limits(config)
    config.additional_config["vllm_gr_limits"] = asdict(limits)
    return config


def _admit(config: Any, request: Any, *, bound: bool) -> None:
    """Admission with CUDA as the selected platform; EngineCore binds its check at startup."""
    with patch.object(platforms, "get_current_gr_platform", return_value=CudaGRPlatform()):
        validator = engine_request_validator(config) if bound else None
        validate_gr_device_config(config, request, platform_validator=validator)


def _steps(max_tokens: int, capacity: int) -> str:
    return (
        r"^excluded_sids needs 3-token SIDs: the request must use max_tokens=3, not counting "
        r"begin/end tokens \(5 counting both\), and gr.max_decode_steps must be at least 3; "
        f"got max_tokens={max_tokens} without begin/end tokens, gr.max_decode_steps={capacity}$"
    )


@pytest.mark.parametrize("bound", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("settings", "vocab", "max_tokens", "sids", "error"),
    [
        # Without a list nothing is checked, even where a list would be refused.
        (_UNCONSTRAINED, 2**22, 5, None, None),
        (_ON, 6, 3, [[1, 4, 5]], None),
        (_ON, 2**21 - 1, 3, [[0, 0, 2**21 - 2]], None),
        ({}, 6, 3, [[1, 4, 3]], r"^excluded_sids is not .* \(gr\.enable_sid_exclusions\)$"),
        # Without a catalog, step 2 holds a SID's last token only in a 3-token request.
        (_FREE, 6, 3, [[1, 4, 3]], None),
        (_FREE | {"beam_max_decode_steps": 6}, 6, 4, [[1, 4, 3]], _steps(4, 6)),
        (
            _FREE | {"beam_max_decode_steps": 2},
            6,
            3,
            [[1, 4, 3]],
            r"^excluded_sids on CUDA needs gr\.max_decode_steps of at least 3; it is 2$",
        ),
        (_ON, 6, 3, [[1, 4]], r"^excluded_sids for prompt 1 has 2 tokens per SID, not 3$"),
        (_ON, 2**21, 3, [[1, 4, 3]], "at most 2097151 tokens; this model has 2097152"),
        (
            _ON,
            6,
            3,
            [[1, 4, 3], [1, 6, 0]],
            r"^excluded_sids SID \[1, 6, 0\] has token 6, .* \[0, 6\)$",
        ),
    ],
)
def test_cuda_admits_excluded_sids_only_where_the_runner_enforces_them(
    settings: dict[str, Any],
    vocab: int,
    max_tokens: int,
    sids: Any,
    error: str | None,
    bound: bool,
) -> None:
    config = _cuda_config(GRConfig(**({"constraint": table_constraint()} | settings)), vocab)
    listed = None if sids is None else np.array(sids, dtype=np.int32)
    request = _request(listed, max_tokens=max_tokens)
    if listed is not None:
        # Prompt 0 sends a valid list, so each check must reach every listed prompt.
        first = SimpleNamespace(excluded_sids=np.array([[1, 4, 3]], np.int32))
        request.items = (first, request.items[1])
    if error is None:
        _admit(config, request, bound=bound)
    else:
        with pytest.raises(GRDeviceRequestError, match=error):
            _admit(config, request, bound=bound)


@pytest.mark.parametrize("bound", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("settings", "vocab", "deployment_reason"),
    [
        (_ON, 2**21, "at most 2097151 tokens"),
        (_ON | {"beam_max_decode_steps": 2}, 6, "gr.max_decode_steps of at least 3; it is 2"),
    ],
)
def test_a_deployment_that_refuses_every_list_says_so_first(
    settings: dict[str, Any], vocab: int, deployment_reason: str, bound: bool
) -> None:
    config = _cuda_config(GRConfig(**({"constraint": table_constraint()} | settings)), vocab)
    request = _request(np.array([[1, 4, 3]], dtype=np.int32), max_tokens=4)
    with pytest.raises(GRDeviceRequestError) as error:
        _admit(config, request, bound=bound)
    assert deployment_reason in str(error.value)


def test_cuda_advertises_lists_only_where_the_deployment_can_enforce_them() -> None:
    for settings, vocab, advertised in (
        ({}, 6, False),
        (_ON, 6, True),
        (_ON | _UNCONSTRAINED, 6, True),
        (_ON, 2**21, False),
        (_ON | {"beam_max_decode_steps": 2}, 6, False),
    ):
        config = _cuda_config(GRConfig(**({"constraint": table_constraint()} | settings)), vocab)
        limits = CudaGRPlatform().get_beam_limits(config)
        assert limits.supports_sid_exclusions is advertised


@pytest.mark.parametrize(  # type: ignore[misc]
    ("settings", "vocab", "reason"),
    [
        ({}, 2**22, None),
        (_ON, 2**21 - 1, None),
        (_ON | _UNCONSTRAINED, 6, None),
        (_ON, 2**21, "the model vocabulary has 2097152 tokens, more than 2097151"),
        (_ON | {"beam_max_decode_steps": 2}, 6, "gr.max_decode_steps=2 is below 3"),
    ],
)
def test_cuda_startup_names_why_an_opt_in_takes_no_list(
    settings: dict[str, Any], vocab: int, reason: str | None
) -> None:
    from vllm_gr.platforms.cuda.platform import sid_exclusions_unusable

    config = _cuda_config(GRConfig(**({"constraint": table_constraint()} | settings)), vocab)
    assert sid_exclusions_unusable(config) == reason
