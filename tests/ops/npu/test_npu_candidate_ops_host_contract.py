# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""Host contracts for the NPU candidate-selection wrappers.

The full-vocabulary baseline is pure PyTorch, and both wrappers validate
tensor geometry before any device dispatch, so these contracts run on CPU.
Device-side precision, tie handling and graph behavior are covered by the
npu_test suites; this file locks the input contracts, the pure-torch
selection semantics and the stubbed-operator dispatch shape.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from tests.helpers.paths import REPO_ROOT

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

ROOT = REPO_ROOT


def load_source(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def unconstrained() -> Any:
    return load_source(ROOT / "vllm_gr/ops/npu/unconstrained_topk.py", "_unconstrained_topk_host")


@pytest.fixture
def wrapper(monkeypatch: pytest.MonkeyPatch) -> Any:
    module = load_source(
        ROOT / "vllm_gr/ops/npu/rec_constrained_topk.py", "_rec_constrained_topk_host"
    )
    # The host contract needs no device library; every test stubs the loader.
    monkeypatch.setattr(module, "_custom_ops", lambda: None)
    return module


@pytest.fixture
def loader() -> Any:
    return load_source(ROOT / "vllm_gr/ops/npu/_xllm_loader.py", "_xllm_loader_host")


# ---------------------------------------------------------------------------
# Full-vocabulary baseline: input contracts
# ---------------------------------------------------------------------------


def test_unconstrained_rejects_non_2d_or_empty_logits(unconstrained: Any) -> None:
    for logits in (
        torch.arange(6, dtype=torch.float32),
        torch.empty((0, 4), dtype=torch.float32),
        torch.empty((2, 0), dtype=torch.float32),
    ):
        with pytest.raises(ValueError, match="non-empty two-dimensional"):
            unconstrained.select_unconstrained_candidates(
                logits, torch.ones(1, dtype=torch.float32), 4
            )


def test_unconstrained_rejects_unsupported_logits_dtype(unconstrained: Any) -> None:
    logits = torch.zeros((2, 8), dtype=torch.float64)
    with pytest.raises(TypeError, match="float16, bfloat16, or float32"):
        unconstrained.select_unconstrained_candidates(logits, torch.ones(2, dtype=torch.float32), 4)


def test_unconstrained_rejects_invalid_top_k(unconstrained: Any) -> None:
    logits = torch.zeros((2, 8), dtype=torch.float32)
    temperatures = torch.ones(2, dtype=torch.float32)
    for top_k in (0, -1, True, 2.5):
        # ``True`` is an ``int`` subclass and must not pass the exact-type check.
        with pytest.raises(ValueError, match="positive integer"):
            unconstrained.select_unconstrained_candidates(logits, temperatures, top_k)


def test_unconstrained_rejects_temperature_device_mismatch(unconstrained: Any) -> None:
    logits = torch.zeros((2, 8), dtype=torch.float32)
    temperatures = torch.empty(2, dtype=torch.float32, device="meta")
    with pytest.raises(ValueError, match="share logits.device"):
        unconstrained.select_unconstrained_candidates(logits, temperatures, 4)


def test_unconstrained_rejects_invalid_temperature_shape(unconstrained: Any) -> None:
    logits = torch.zeros((2, 8), dtype=torch.float32)
    for temperatures in (
        torch.ones((2, 1), dtype=torch.float32),
        torch.ones(3, dtype=torch.float32),
    ):
        with pytest.raises(ValueError, match="one value or one value per row"):
            unconstrained.select_unconstrained_candidates(logits, temperatures, 4)


def test_unconstrained_rejects_unsupported_temperature_dtype(unconstrained: Any) -> None:
    logits = torch.zeros((2, 8), dtype=torch.float32)
    with pytest.raises(TypeError, match="float16, bfloat16, or float32"):
        unconstrained.select_unconstrained_candidates(logits, torch.ones(2, dtype=torch.float64), 4)


# ---------------------------------------------------------------------------
# Full-vocabulary baseline: pure-torch selection semantics on CPU
# ---------------------------------------------------------------------------


def test_unconstrained_cpu_selection_matches_host_enumeration(unconstrained: Any) -> None:
    """NaN/inf exclusion, ascending tie order and padding hold without a device.

    This is the CPU twin of ``test_npu_topk_matches_independent_host_enumeration``:
    the baseline is documented as pure PyTorch, so the same host enumeration must
    agree even where no Ascend runtime exists.
    """
    vocab = 97
    host = torch.randn((5, vocab), generator=torch.Generator().manual_seed(131))
    host[0].zero_()  # Every score ties; token IDs must come out ascending.
    host[1].fill_(-float("inf"))
    host[1, 17], host[1, 30], host[1, 5] = 1.0, 0.0, -0.0
    host[1, 1], host[1, 2] = float("nan"), float("inf")
    host[2].fill_(float("nan"))
    host[3].fill_(float("inf"))
    host[4, :3] = torch.tensor([1.0, 1.0, 0.5])
    temperatures = torch.tensor([0.0, 0.5, 1.0, 2.0, 3.0])
    # A padded row stride must not make adjacent requests bleed into one another.
    storage = torch.empty((5, vocab + 7), dtype=torch.float32)
    logits = storage[:, :vocab]
    logits.copy_(host)
    actual = unconstrained.select_unconstrained_candidates(logits, temperatures, 16)
    ids, scores, masks = actual.token_ids, actual.logprobs, actual.valid_mask
    assert ids.dtype == torch.int32
    assert scores.dtype == torch.float32
    assert masks.dtype == torch.bool
    assert ids.shape == scores.shape == masks.shape == (5, 16)
    for row, values in enumerate(host.tolist()):
        temperature = temperatures[row].item() or 1.0
        finite = [
            (index, value / temperature)
            for index, value in enumerate(values)
            if math.isfinite(value)
        ]
        ordered = sorted(finite, key=lambda pair: (-pair[1], pair[0]))[:16]
        count = len(ordered)
        assert ids[row, :count].tolist() == [index for index, _ in ordered]
        assert masks[row, :count].tolist() == [True] * count
        assert masks[row, count:].tolist() == [False] * (16 - count)
        if count:
            maximum = max(value for _, value in finite)
            denominator = math.log(math.fsum(math.exp(value - maximum) for _, value in finite))
            expected = torch.tensor([(value - maximum) - denominator for _, value in ordered])
            torch.testing.assert_close(scores[row, :count], expected, rtol=1e-5, atol=2e-5)
        assert torch.isneginf(scores[row, count:]).all()
        assert (ids[row, count:] == 0).all()
        assert not torch.isnan(scores[row]).any()


# ---------------------------------------------------------------------------
# Constrained Top-K wrapper: dispatch contract through a stubbed operator
# ---------------------------------------------------------------------------


def _stub_ops(op: Any) -> ModuleType:
    stub = ModuleType("custom_ops_lib")
    setattr(stub, "rec_constrained_topk", op)
    return stub


def _wrapper_args(step: int, offsets1: Any, offsets2: Any) -> dict[str, Any]:
    return {
        "logits": torch.zeros((2, 8), dtype=torch.float32),
        "sequence_group": torch.zeros(2, dtype=torch.int64),
        "first_token_ids": torch.zeros(2, dtype=torch.int64),
        "prefix1_offsets": offsets1,
        "prefix1_values": torch.zeros(4, dtype=torch.int64),
        "prefix1_pair_keys": torch.zeros(4, dtype=torch.int64),
        "prefix2_value_offsets": offsets2,
        "prefix2_values": torch.zeros(4, dtype=torch.int64),
        "temperatures": torch.zeros(2, dtype=torch.float32),
        "current_step": step,
        "top_k": 4,
    }


def test_wrapper_raises_runtime_error_without_custom_ops(wrapper: Any) -> None:
    # The fixture already stubs the loader to return None.
    args = _wrapper_args(1, torch.tensor([0, 2]), torch.tensor([0]))
    with pytest.raises(RuntimeError, match="cannot be imported"):
        wrapper.rec_constrained_topk_npu(**args)
    with pytest.raises(RuntimeError, match="use the Torch implementation instead"):
        wrapper.rec_constrained_topk_npu(**args)


def test_wrapper_raises_when_operator_is_missing(wrapper: Any, monkeypatch: Any) -> None:
    monkeypatch.setattr(wrapper, "_custom_ops", lambda: ModuleType("custom_ops_lib"))
    args = _wrapper_args(1, torch.tensor([0, 2]), torch.tensor([0]))
    with pytest.raises(RuntimeError, match="does not export rec_constrained_topk"):
        wrapper.rec_constrained_topk_npu(**args)


def test_unavailable_reason_describes_each_failure(wrapper: Any, monkeypatch: Any) -> None:
    assert wrapper.unavailable_reason() == "custom_ops_lib cannot be imported"
    monkeypatch.setattr(wrapper, "_custom_ops", lambda: ModuleType("custom_ops_lib"))
    assert wrapper.unavailable_reason() == "custom_ops_lib does not export rec_constrained_topk"
    monkeypatch.setattr(wrapper, "_custom_ops", lambda: _stub_ops(Mock()))
    assert wrapper.unavailable_reason() == ""


def test_resolve_returns_the_operator_when_available(wrapper: Any, monkeypatch: Any) -> None:
    operation = Mock()
    monkeypatch.setattr(wrapper, "_custom_ops", lambda: _stub_ops(operation))
    assert wrapper.resolve_rec_constrained_topk_npu() is operation
    monkeypatch.setattr(wrapper, "_custom_ops", lambda: None)
    with pytest.raises(RuntimeError, match="cannot be imported"):
        wrapper.resolve_rec_constrained_topk_npu()


def test_wrapper_resolves_step_one_degree_from_offsets(wrapper: Any, monkeypatch: Any) -> None:
    operation = Mock(return_value=(torch.zeros(2, 4), torch.zeros(2, 4)))
    monkeypatch.setattr(wrapper, "_custom_ops", lambda: _stub_ops(operation))
    offsets = torch.tensor([0, 2, 5])  # degrees 2 and 3; the maximum is 3.
    args = _wrapper_args(1, offsets, torch.tensor([0]))
    wrapper.rec_constrained_topk_npu(**args)
    dispatched = operation.call_args.args
    # Bound 0 means auto: the wrapper resolves and dispatches the maximum.
    assert dispatched[11] == 3


def test_wrapper_rejects_undersized_or_negative_degree_bound(
    wrapper: Any, monkeypatch: Any
) -> None:
    operation = Mock()
    monkeypatch.setattr(wrapper, "_custom_ops", lambda: _stub_ops(operation))
    offsets = torch.tensor([0, 2, 5])  # actual maximum degree is 3.
    for bound in (2, -1):
        args = _wrapper_args(1, offsets, torch.tensor([0]))
        args["max_prefix1_degree"] = bound
        with pytest.raises(ValueError, match="max_prefix1_degree"):
            wrapper.rec_constrained_topk_npu(**args)
    assert operation.call_count == 0


def test_wrapper_resolves_step_two_degree_from_value_offsets(
    wrapper: Any, monkeypatch: Any
) -> None:
    operation = Mock(return_value=(torch.zeros(2, 4), torch.zeros(2, 4)))
    monkeypatch.setattr(wrapper, "_custom_ops", lambda: _stub_ops(operation))
    offsets1 = torch.tensor([0, 7, 9])  # degrees 7 and 2; step 2 must not use these.
    offsets2 = torch.tensor([0, 4])  # degree 4.
    args = _wrapper_args(2, offsets1, offsets2)
    args["max_prefix2_degree"] = 0
    wrapper.rec_constrained_topk_npu(**args)
    dispatched = operation.call_args.args
    assert dispatched[11] == 0  # step 2 leaves prefix1 alone.
    assert dispatched[12] == 4  # prefix2 auto-resolves to its own maximum.


def test_wrapper_keeps_explicit_sufficient_degree_bound(wrapper: Any, monkeypatch: Any) -> None:
    operation = Mock(return_value=(torch.zeros(2, 4), torch.zeros(2, 4)))
    monkeypatch.setattr(wrapper, "_custom_ops", lambda: _stub_ops(operation))
    args = _wrapper_args(1, torch.tensor([0, 2, 5]), torch.tensor([0]))
    args["max_prefix1_degree"] = 9
    wrapper.rec_constrained_topk_npu(**args)
    assert operation.call_args.args[11] == 9


def test_wrapper_skips_degree_resolution_on_other_steps(wrapper: Any, monkeypatch: Any) -> None:
    operation = Mock(return_value=(torch.zeros(2, 4), torch.zeros(2, 4)))
    monkeypatch.setattr(wrapper, "_custom_ops", lambda: _stub_ops(operation))
    offsets = torch.tensor([0, 2, 5])
    for step in (0, 3):
        args = _wrapper_args(step, offsets, offsets)
        wrapper.rec_constrained_topk_npu(**args)
        # Steps outside 1/2 own their degree bounds upstream; none are resolved.
        assert operation.call_args.args[11] == 0
        assert operation.call_args.args[12] == 0


def test_wrapper_widens_bfloat16_logits_to_float32(wrapper: Any, monkeypatch: Any) -> None:
    operation = Mock(return_value=(torch.zeros(2, 4), torch.zeros(2, 4)))
    monkeypatch.setattr(wrapper, "_custom_ops", lambda: _stub_ops(operation))
    args = _wrapper_args(1, torch.tensor([0]), torch.tensor([0]))
    args["logits"] = torch.zeros((2, 8), dtype=torch.bfloat16)
    wrapper.rec_constrained_topk_npu(**args)
    dispatched = operation.call_args.args
    assert dispatched[0].dtype == torch.float32
    # The wrapper must not mutate the caller's tensor.
    assert args["logits"].dtype == torch.bfloat16


def test_wrapper_forwards_the_shared_operator_signature(wrapper: Any, monkeypatch: Any) -> None:
    operation = Mock(return_value=(torch.zeros(2, 4), torch.zeros(2, 4)))
    monkeypatch.setattr(wrapper, "_custom_ops", lambda: _stub_ops(operation))
    args = _wrapper_args(1, torch.tensor([0]), torch.tensor([0]))
    wrapper.rec_constrained_topk_npu(**args)
    dispatched = operation.call_args.args
    assert len(dispatched) == 13
    for index, name in enumerate(
        (
            "logits",
            "sequence_group",
            "first_token_ids",
            "prefix1_offsets",
            "prefix1_values",
            "prefix1_pair_keys",
            "prefix2_value_offsets",
            "prefix2_values",
            "temperatures",
        )
    ):
        assert dispatched[index] is args[name], name
    assert dispatched[9] == 1  # current_step
    assert dispatched[10] == 4  # top_k


# ---------------------------------------------------------------------------
# Lazy xLLM loader: availability probes without a vendor library
# ---------------------------------------------------------------------------


def test_loader_reports_missing_custom_ops(loader: Any, monkeypatch: Any) -> None:
    monkeypatch.setattr(
        "torch.utils.cpp_extension.load",
        Mock(side_effect=RuntimeError("no vendor library")),
        raising=False,
    )
    assert loader.custom_ops() is None
    assert loader.has_op("anything") is False


def test_loader_has_op_requires_a_callable_operator(loader: Any, monkeypatch: Any) -> None:
    stub = ModuleType("custom_ops_lib")
    setattr(stub, "op", Mock())
    setattr(stub, "attribute", "not-callable")
    monkeypatch.setitem(sys.modules, "custom_ops_lib", stub)
    assert loader.custom_ops() is stub
    assert loader.has_op("op") is True
    assert loader.has_op("attribute") is False
    assert loader.has_op("missing") is False


def test_loader_load_is_idempotent_when_torch_already_owns_the_extension(
    loader: Any, monkeypatch: Any
) -> None:
    # load_xllm_ops returns before touching cpp_extension once torch.ops
    # owns the extension namespace.
    monkeypatch.setattr(torch.ops, "xllm_ops", Mock(), raising=False)
    load_probe = Mock(side_effect=AssertionError("must not load when torch owns the extension"))
    monkeypatch.setattr("torch.utils.cpp_extension.load", load_probe, raising=False)
    loader.load_xllm_ops()
    load_probe.assert_not_called()
