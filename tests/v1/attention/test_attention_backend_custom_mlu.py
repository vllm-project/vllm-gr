# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Cambricon capability contract for MLU Beam attention."""

import pytest

pytestmark = [pytest.mark.l1, pytest.mark.mlu_test]


def test_mlu_beam_attention_accepts_mlu580_capability() -> None:
    pytest.importorskip("vllm_mlu", reason="Cambricon runtime is not installed")
    from vllm.platforms.interface import DeviceCapability

    from vllm_gr.v1.attention.backends.beam_attn_mlu import MLUBeamAttentionBackend

    supports = MLUBeamAttentionBackend.supports_compute_capability
    assert supports(DeviceCapability(6, 0))
    assert not supports(None)
    assert not supports(DeviceCapability(5, 0))
    assert not supports(DeviceCapability(8, 0))
