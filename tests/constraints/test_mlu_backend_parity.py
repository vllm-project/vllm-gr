# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Host parity checks for the MLU Catalog selector's eager tensor path."""

from dataclasses import replace

import pytest
import torch

from vllm_gr.config.models import ConstraintBackendKind
from vllm_gr.constraints.artifact_compiler import ConstraintTableArtifactCompiler
from vllm_gr.constraints.backend import (
    INVALID_LOGIT,
    BackendState,
    ConstraintBackendInfo,
    ConstraintMetadata,
)
from vllm_gr.constraints.cpu_backend import CPUConstraintBackend
from vllm_gr.constraints.mlu_backend import MLUConstraintBackend

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]
_VOCAB_SIZE = 8


class _Tokenizer:
    def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]:
        return [int(token) for token in tokens]


@pytest.fixture  # type: ignore[misc]
def backends() -> tuple[CPUConstraintBackend, MLUConstraintBackend]:
    compiler = ConstraintTableArtifactCompiler(
        _Tokenizer(), _VOCAB_SIZE, tokenizer_digest="sha256:" + "b" * 64
    )
    catalog = (
        ("0", "0", "2"),
        ("0", "7", "1"),
        ("1", "2", "0"),
        ("1", "2", "1"),
        ("1", "2", "4"),
        ("1", "4", "3"),
        ("1", "6", "5"),
        ("3", "7", "1"),
        ("3", "7", "4"),
        ("7", "7", "6"),
    )
    table = compiler.compile_catalog(catalog)
    info = ConstraintBackendInfo(
        table_metadata=table.metadata,
        backend=ConstraintBackendKind.CPU,
        max_top_k=5,
        max_rows=8,
        host_memory_bytes=table.total_bytes,
        device_memory_bytes=0,
    )
    cpu = CPUConstraintBackend(table, info)

    # Replace MLU allocation and stream readiness with CPU-resident fixture tensors.
    # Selection itself uses the production implementation.
    mlu = MLUConstraintBackend.__new__(MLUConstraintBackend)
    mlu._tensors = {
        name: torch.from_numpy(getattr(table, name).copy()) for name in table.tensor_names
    }
    mlu._device = torch.device("cpu")
    mlu._info = replace(info, backend=ConstraintBackendKind.PLATFORM)
    mlu._state = BackendState.READY
    return cpu, mlu


@pytest.mark.parametrize("step", [0, 1, 2])  # type: ignore[misc]
@pytest.mark.parametrize("top_k", [2, 5])  # type: ignore[misc]
def test_mlu_catalog_stages_match_cpu(
    backends: tuple[CPUConstraintBackend, MLUConstraintBackend], step: int, top_k: int
) -> None:
    cpu, mlu = backends
    logits = torch.tensor(
        [[-2.0, 3.0, -1.0, 4.0, 3.5, 2.0, 5.0, 9.0], [8.0, 5.0, 6.0, 4.0, 9.0, 3.0, 2.0, 1.0]]
    )
    metadata = ConstraintMetadata(
        torch.tensor([[1, 2, 0], [3, 7, 0]], dtype=torch.int32),
        torch.tensor([0.0, 2.0]),
        step,
        top_k,
    )
    reference = cpu.select(logits, metadata)
    actual = mlu.select(logits, metadata)
    # The first row has a degree above K=2 at every step. The highest score
    # among its legal tokens comes after the first two entries in the Trie.
    assert actual.token_ids[0, 0].item() == (7, 6, 4)[step]
    assert actual.token_ids.shape == (2, top_k)
    torch.testing.assert_close(actual.valid_mask, reference.valid_mask)
    torch.testing.assert_close(
        actual.token_ids[reference.valid_mask], reference.token_ids[reference.valid_mask]
    )
    torch.testing.assert_close(actual.logprobs, reference.logprobs, rtol=0, atol=0)
    assert not actual.token_ids[~actual.valid_mask].any()


def test_mlu_catalog_rejects_out_of_range_pair_components(
    backends: tuple[CPUConstraintBackend, MLUConstraintBackend],
) -> None:
    cpu, mlu = backends
    prefixes = torch.tensor(
        [
            [1, 2, 0],  # Valid pair, also the raw key for (0, 10) and (2, -6).
            [0, 10, 0],
            [2, -6, 0],
            [-1, 0, 0],  # Clamping gives the valid pair (0, 0).
            [8, 7, 0],  # Clamping gives the valid pair (7, 7).
            [3, 8, 0],  # Clamping gives the valid pair (3, 7).
            [0, -1, 0],  # Clamping gives the valid pair (0, 0).
            [7, 6, 0],  # In range, but absent from the table.
        ],
        dtype=torch.int32,
    )
    logits = torch.arange(_VOCAB_SIZE, dtype=torch.float32).repeat(len(prefixes), 1)
    metadata = ConstraintMetadata(prefixes, torch.ones(1), 2, 2)
    reference = cpu.select(logits, metadata)
    actual = mlu.select(logits, metadata)

    assert actual.token_ids[0].tolist() == [4, 1]
    assert actual.valid_mask.sum(dim=1).tolist() == [2, 0, 0, 0, 0, 0, 0, 0]
    assert not actual.token_ids[1:].any()
    torch.testing.assert_close(actual.valid_mask, reference.valid_mask)
    torch.testing.assert_close(actual.logprobs, reference.logprobs, rtol=0, atol=0)


def test_mlu_catalog_keeps_legal_negative_infinity_ahead_of_padding(
    backends: tuple[CPUConstraintBackend, MLUConstraintBackend],
) -> None:
    cpu, mlu = backends
    logits = torch.full((1, _VOCAB_SIZE), float("-inf"))
    metadata = ConstraintMetadata(torch.tensor([[1, 2, 0]], dtype=torch.int32), torch.ones(1), 2, 5)
    reference = cpu.select(logits, metadata)
    actual = mlu.select(logits, metadata)

    assert actual.valid_mask.tolist() == [[True, True, True, False, False]]
    assert actual.token_ids.tolist() == [[0, 1, 4, 0, 0]]
    assert set(actual.token_ids[actual.valid_mask].tolist()) == set(
        reference.token_ids[reference.valid_mask].tolist()
    )
    assert torch.isneginf(actual.logprobs[actual.valid_mask]).all()
    assert (actual.logprobs[~actual.valid_mask] == INVALID_LOGIT).all()
    torch.testing.assert_close(actual.logprobs, reference.logprobs, rtol=0, atol=0)


def test_mlu_catalog_keeps_nan_out_of_top_k_and_signals_poisoned_scores(
    backends: tuple[CPUConstraintBackend, MLUConstraintBackend],
) -> None:
    cpu, mlu = backends
    logits = torch.tensor([[0.0, float("nan"), 1.0, 0.0, 3.0, 0.0, 0.0, 0.0]])
    metadata = ConstraintMetadata(torch.tensor([[1, 2, 0]], dtype=torch.int32), torch.ones(1), 2, 1)
    reference = cpu.select(logits, metadata)
    actual = mlu.select(logits, metadata)

    assert actual.token_ids.tolist() == [[4]]
    assert actual.valid_mask.tolist() == [[True]]
    assert torch.isnan(actual.logprobs).all()
    torch.testing.assert_close(actual.token_ids, reference.token_ids)
    torch.testing.assert_close(actual.logprobs, reference.logprobs, equal_nan=True)
