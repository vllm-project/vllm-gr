# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check the independent reference and tie-breaking rules without loading weights."""

import math
from pathlib import Path
from types import SimpleNamespace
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


def test_prompts_follow_full_attention_group() -> None:
    from tests.helpers.qwen35_kv import qwen35_groups

    groups = qwen35_groups()
    scheduler = SimpleNamespace(kv_cache_config=SimpleNamespace(kv_cache_groups=groups))
    core = SimpleNamespace(scheduler=scheduler)
    engine = SimpleNamespace(engine_core=SimpleNamespace(engine_core=core))
    block_size = parity._full_attention_block_size(SimpleNamespace(llm_engine=engine))
    assert block_size == groups[1].block_size == 16
    prompts = parity._prompts(block_size)
    assert [len(ids) for ids in prompts] == [
        2,
        17,
        128,
        200,
        15,
        16,
        17,
        31,
        32,
        33,
        parity._MAX_MODEL_LEN - 1,
        2,
    ]
    assert prompts[0] == prompts[-1]


def test_prefill_crosses_noncontiguous_blocks() -> None:
    from vllm_gr.v1.beam.dispatch import GR_STAGE_OUTPUT_ATTR

    # GDN groups flank the full-attention group. Each has its own state slot.
    mapping = SimpleNamespace(
        full_attention_group_id=1,
        full_attention_block_size=4,
        layers=[
            SimpleNamespace(layer_name=name, kv_cache_group_id=i)
            for i, name in enumerate(("first", "full", "last"))
        ],
    )
    request = SimpleNamespace(block_ids=([8], [5, 2, 7], [9]))
    stage = SimpleNamespace(kv_blocks=((5, 2, 7),))
    output = SimpleNamespace(scheduled_new_reqs=[request])
    setattr(output, GR_STAGE_OUTPUT_ATTR, {"req": stage})
    full = SimpleNamespace(
        num_actual_tokens=9,
        block_size=4,
        block_table=torch.tensor([[5, 2, 7, 0]]),
        slot_mapping=torch.tensor([20, 21, 22, 23, 8, 9, 10, 11, 28]),
    )
    metadata = {
        "first": SimpleNamespace(num_prefill_tokens=9, prefill_state_indices=torch.tensor([8])),
        "full": full,
        "last": SimpleNamespace(num_prefill_tokens=9, prefill_state_indices=torch.tensor([9])),
    }
    parity._check_prefill_cache(mapping, output, metadata, 9, 4)
    full.slot_mapping[4] = 24  # Incorrectly assume adjacent physical pages.
    with pytest.raises(AssertionError):
        parity._check_prefill_cache(mapping, output, metadata, 9, 4)
    full.slot_mapping[4] = 8
    metadata["last"].prefill_state_indices[0] = 8
    with pytest.raises(AssertionError):
        parity._check_prefill_cache(mapping, output, metadata, 9, 4)
