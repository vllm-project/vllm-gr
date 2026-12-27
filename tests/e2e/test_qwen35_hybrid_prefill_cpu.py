# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check the independent reference and tie-breaking rules without loading weights."""

import math
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from tests.e2e import test_qwen35_hybrid_prefill_gpu as parity

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def test_native_reference_isolated_from_gr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_PLUGINS", "vllm_gr")
    path = tmp_path / "native.pt"
    with patch("subprocess.run") as run:
        parity._run_engine("VLLM_GR_QWEN35_MODEL", path)
        parity._run_engine("VLLM_GR_QWEN35_MODEL", path, 4)
    native, gr = run.call_args_list
    assert native.kwargs["env"]["VLLM_PLUGINS"] == ""
    assert gr.kwargs["env"]["VLLM_PLUGINS"] == "vllm_gr"
    assert gr.args[0] == [*native.args[0], "4"]


def test_native_parity_checks_full_vocabulary_rank_and_scores() -> None:
    native = torch.tensor([0.0, 2.0, 4.0, 2.0, -1.0])
    actual = native.bfloat16()
    tokens = [2, 1]
    expected = native.log_softmax(-1)[tokens]
    scores = expected.tolist()
    parity._check_parity(native, expected, actual, 2, tokens, scores)

    # Same winners, but the wrong logit for a token outside Top-K.
    drift = actual.clone()
    drift[-1] -= 1
    with pytest.raises(AssertionError):
        parity._check_parity(native, expected, drift, 2, tokens, scores)
    # A tie at the cutoff must prefer the lower token ID.
    with pytest.raises(AssertionError):
        parity._check_parity(native, expected, actual, 2, [2, 3], scores)
    with pytest.raises(AssertionError):
        parity._check_parity(native, expected, actual, 2, tokens, [scores[0], scores[1] + 1e-4])

    with pytest.raises(AssertionError):
        parity._check_parity(native, expected + 1e-4, actual, 2, tokens, scores)
    # A common error in both engines must still fail the FP64 cross-check.
    shifted = expected + 1e-4
    with pytest.raises(AssertionError):
        parity._check_parity(native, shifted, actual, 2, tokens, shifted.tolist())


def test_native_parity_large_vocabulary() -> None:
    # One strong logit and many small contributions to the denominator.
    native = torch.full((248320,), -16.0)
    native[0] = 0
    score = -math.log1p((native.numel() - 1) * math.exp(-16))
    parity._check_parity(native, torch.tensor([score]), native.bfloat16(), 1, [0], [score])
