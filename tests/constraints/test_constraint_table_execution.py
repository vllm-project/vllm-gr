# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Tests for the ConstrainedTopKExecution protocol and platform adapters."""

from __future__ import annotations

import importlib
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch

from vllm_gr.constraints.compiler import (
    ConstraintTableCompiler,
    ConstraintTableResource,
)
from vllm_gr.constraints.execution import (
    INVALID_LOGIT,
    ConstrainedTopKTensorResult,
    TorchConstrainedTopKExecution,
)
from vllm_gr.constraints.json_compiler import compile_relations_json


@pytest.fixture  # type: ignore[misc]
def tokenizer() -> MagicMock:
    result = MagicMock()
    result.convert_tokens_to_ids.side_effect = lambda values: [int(value) for value in values]
    result.get_vocab.return_value = {str(i): i for i in range(100)}
    return result


def _build_resource(tokenizer: MagicMock, vocab_size: int = 20) -> ConstraintTableResource:
    document = compile_relations_json([["1", "2", "3"], ["1", "4", "5"], ["7", "8", "9"]])
    return ConstraintTableCompiler(tokenizer, vocab_size).compile(document)


def test_tensor_result_validates_shape() -> None:
    result = ConstrainedTopKTensorResult(
        top_tokens=torch.zeros(2, 3, dtype=torch.int32),
        top_logprobs=torch.zeros(2, 3),
        valid_mask=torch.ones(2, 3, dtype=torch.bool),
    )
    assert result.rows == 2
    assert result.top_k == 3

    with pytest.raises(ValueError, match="same shape"):
        ConstrainedTopKTensorResult(
            top_tokens=torch.zeros(2, 3),
            top_logprobs=torch.zeros(2, 4),
            valid_mask=torch.ones(2, 3, dtype=torch.bool),
        )

    with pytest.raises(ValueError, match="2-D"):
        ConstrainedTopKTensorResult(
            top_tokens=torch.zeros(3),
            top_logprobs=torch.zeros(3),
            valid_mask=torch.ones(3, dtype=torch.bool),
        )


def test_load_tables_copies_to_device_tensors(tokenizer: MagicMock) -> None:
    resource = _build_resource(tokenizer)
    execution = TorchConstrainedTopKExecution(device="cpu")
    execution.load_tables(resource)

    tables = execution._tables  # noqa: SLF001
    assert set(tables) == {
        "first_token_ids",
        "prefix1_offsets",
        "prefix1_values",
        "prefix1_pair_keys",
        "prefix2_value_offsets",
        "prefix2_values",
    }
    assert tables["prefix1_offsets"].dtype == torch.int32
    assert tables["prefix1_values"].dtype == torch.int32
    assert tables["prefix1_pair_keys"].dtype == torch.int64
    assert tables["first_token_ids"].dtype == torch.int32
    assert all(t.is_contiguous() for t in tables.values())


def test_load_tables_idempotent_same_digest(tokenizer: MagicMock) -> None:
    resource = _build_resource(tokenizer)
    execution = TorchConstrainedTopKExecution(device="cpu")
    execution.load_tables(resource)
    execution.load_tables(resource)  # same digest -> no-op, no error


def test_load_tables_rejects_different_digest(tokenizer: MagicMock) -> None:
    resource = _build_resource(tokenizer, vocab_size=20)
    execution = TorchConstrainedTopKExecution(device="cpu")
    execution.load_tables(resource)

    other = _build_resource(tokenizer, vocab_size=30)  # different vocab -> different digest
    with pytest.raises(ValueError, match="reloading is not allowed"):
        execution.load_tables(other)


def test_run_before_load_fails(tokenizer: MagicMock) -> None:
    execution = TorchConstrainedTopKExecution(device="cpu")
    with pytest.raises(RuntimeError, match="not loaded"):
        execution.run(
            torch.randn(2, 20),
            torch.zeros(2, 1, 1, dtype=torch.int32),
            torch.zeros(0),
            0,
            2,
        )


def test_run_step0_prefill_returns_expected_shape(tokenizer: MagicMock) -> None:
    resource = _build_resource(tokenizer)
    execution = TorchConstrainedTopKExecution(device="cpu")
    execution.load_tables(resource)

    logits = torch.randn(2, 20)
    sequence_group = torch.zeros(2, 1, 1, dtype=torch.int32)
    result = execution.run(logits, sequence_group, torch.zeros(0), 0, 2)

    assert tuple(result.top_tokens.shape) == (2, 2)
    assert result.top_logprobs.shape == result.top_tokens.shape
    assert result.top_tokens.dtype == torch.int32
    assert result.top_logprobs.dtype == torch.float32
    assert result.valid_mask.dtype == torch.bool


def test_run_step1_decode_returns_expected_shape(tokenizer: MagicMock) -> None:
    resource = _build_resource(tokenizer)
    execution = TorchConstrainedTopKExecution(device="cpu")
    execution.load_tables(resource)

    # batch=2, width=2 -> 4 rows, one per parent beam.
    logits = torch.randn(4, 20)
    sequence_group = torch.zeros(2, 2, 5, dtype=torch.int32)
    result = execution.run(logits, sequence_group, torch.zeros(0), 1, 2)

    assert tuple(result.top_tokens.shape) == (4, 2)


def test_run_rejects_bad_prefill_shape(tokenizer: MagicMock) -> None:
    resource = _build_resource(tokenizer)
    execution = TorchConstrainedTopKExecution(device="cpu")
    execution.load_tables(resource)

    with pytest.raises(ValueError, match="must be \\[B, 1, 1\\]"):
        execution.run(
            torch.randn(2, 20), torch.zeros(2, 2, 1, dtype=torch.int32), torch.zeros(0), 0, 2
        )


def test_run_rejects_bad_decode_rows(tokenizer: MagicMock) -> None:
    resource = _build_resource(tokenizer)
    execution = TorchConstrainedTopKExecution(device="cpu")
    execution.load_tables(resource)

    # batch=2, width=2 -> rows must be 4, not 3.
    with pytest.raises(ValueError, match="batch\\*width"):
        execution.run(
            torch.randn(3, 20), torch.zeros(2, 2, 5, dtype=torch.int32), torch.zeros(0), 1, 2
        )


def test_run_rejects_unsupported_step(tokenizer: MagicMock) -> None:
    resource = _build_resource(tokenizer)
    execution = TorchConstrainedTopKExecution(device="cpu")
    execution.load_tables(resource)

    with pytest.raises(ValueError, match="expected 0, 1, or 2"):
        execution.run(
            torch.randn(2, 20), torch.zeros(2, 1, 1, dtype=torch.int32), torch.zeros(0), 3, 2
        )


def test_padding_validity_is_structural(tokenizer: MagicMock) -> None:
    resource = _build_resource(tokenizer)
    execution = TorchConstrainedTopKExecution(device="cpu")
    execution.load_tables(resource)

    # A catalog row whose valid candidates are < top_k: force a wide top_k.
    logits = torch.randn(2, 20)
    sequence_group = torch.zeros(2, 1, 1, dtype=torch.int32)
    result = execution.run(logits, sequence_group, torch.zeros(0), 0, 8)

    # Padding may retain the finite operator sentinel, but the explicit mask is
    # authoritative and independent of score magnitude.
    assert INVALID_LOGIT == -1.0e20
    assert (result.top_logprobs == INVALID_LOGIT).any()
    assert result.valid_mask.shape == result.top_logprobs.shape
    assert result.valid_mask.sum(dim=1).tolist() == [2, 2]


def test_execution_keeps_legal_logprob_at_padding_sentinel_magnitude(
    tokenizer: MagicMock,
) -> None:
    resource = _build_resource(tokenizer)
    execution = TorchConstrainedTopKExecution(device="cpu")
    execution.load_tables(resource)
    logits = torch.zeros(1, 20)
    logits[0, 7] = 1.0e20

    result = execution.run(
        logits,
        torch.zeros(1, 1, 1, dtype=torch.int32),
        torch.ones(1),
        0,
        3,
    )

    assert result.valid_mask.tolist() == [[True, True, False]]
    assert set(result.top_tokens[0][result.valid_mask[0]].tolist()) == {1, 7}
    assert bool((result.top_logprobs[0][result.valid_mask[0]] < (INVALID_LOGIT / 2)).any())


def test_run_rejects_logits_vocab_mismatch(tokenizer: MagicMock) -> None:
    resource = _build_resource(tokenizer)  # vocab_size=20
    execution = TorchConstrainedTopKExecution(device="cpu")
    execution.load_tables(resource)

    with pytest.raises(ValueError, match="vocab_size"):
        execution.run(
            torch.randn(2, 5), torch.zeros(2, 1, 1, dtype=torch.int32), torch.zeros(0), 0, 2
        )


def test_run_requires_positive_top_k_without_device_kernel_limit(tokenizer: MagicMock) -> None:
    resource = _build_resource(tokenizer)
    execution = TorchConstrainedTopKExecution(device="cpu")
    execution.load_tables(resource)
    logits = torch.randn(2, 20)
    sequences = torch.zeros(2, 1, 1, dtype=torch.int32)
    with pytest.raises(ValueError, match="top_k must be positive"):
        execution.run(logits, sequences, torch.zeros(0), 0, 0)
    # Shared Torch selection has no accelerator-specific K limit. Preserve
    # structural validity and padding above the CUDA operator's capacity.
    result = execution.run(logits, sequences, torch.zeros(0), 0, 300)
    assert result.top_tokens.shape == (2, 300)
    assert result.valid_mask.sum(dim=1).tolist() == [2, 2]


def test_run_rejects_bad_temperature_shape(tokenizer: MagicMock) -> None:
    resource = _build_resource(tokenizer)
    execution = TorchConstrainedTopKExecution(device="cpu")
    execution.load_tables(resource)

    # rows=2, temperatures must be [0], [1], or [2].
    with pytest.raises(ValueError, match="must have shape"):
        execution.run(
            torch.randn(2, 20), torch.zeros(2, 1, 1, dtype=torch.int32), torch.zeros(3), 0, 2
        )


def test_run_rejects_prefill_deeper_than_1(tokenizer: MagicMock) -> None:
    """Prefill sequence_group must be exactly [B, 1, 1], not [B, 1, n]."""
    resource = _build_resource(tokenizer)
    execution = TorchConstrainedTopKExecution(device="cpu")
    execution.load_tables(resource)

    with pytest.raises(ValueError, match="must be \\[B, 1, 1\\]"):
        execution.run(
            torch.randn(2, 20), torch.zeros(2, 1, 5, dtype=torch.int32), torch.zeros(0), 0, 2
        )


def test_run_rejects_decode_max_step_le_current_step(tokenizer: MagicMock) -> None:
    resource = _build_resource(tokenizer)
    execution = TorchConstrainedTopKExecution(device="cpu")
    execution.load_tables(resource)

    with pytest.raises(ValueError, match="> current_step"):
        execution.run(
            torch.randn(4, 20), torch.zeros(2, 2, 1, dtype=torch.int32), torch.zeros(0), 1, 2
        )


def test_reset_allows_reload_with_new_digest(tokenizer: MagicMock) -> None:
    """reset() drops the loaded state so a different digest can be loaded."""
    resource_a = _build_resource(tokenizer, vocab_size=20)
    resource_b = _build_resource(tokenizer, vocab_size=30)
    execution = TorchConstrainedTopKExecution(device="cpu")

    execution.load_tables(resource_a)
    with pytest.raises(ValueError, match="reset\\(\\) first"):
        execution.load_tables(resource_b)

    execution.reset()
    assert execution._digest is None  # noqa: SLF001
    assert execution._tables == {}  # noqa: SLF001

    execution.load_tables(resource_b)
    assert execution._digest == resource_b.digest  # noqa: SLF001

    # run works with the new digest's vocab.
    result = execution.run(
        torch.randn(2, 30), torch.zeros(2, 1, 1, dtype=torch.int32), torch.zeros(0), 0, 2
    )
    assert result.top_tokens.dtype == torch.int32


def test_run_wide_degree_takes_bucketed_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """A prefix with > 256 continuations must run via the bucketed top-k path.

    step 1 uses prefix1_offsets; with degree 512 and top_k=8 the width exceeds
    2*top_k, so the operator must dispatch to _bucketed_topk.  We patch the
    wrapper to prove the path is actually taken (step 0 would not exercise it).
    """
    import importlib

    # vllm_gr.ops exports rec_constrained_topk as a *function*; the module that
    # defines _bucketed_topk must be imported by its dotted path.
    ops_module = importlib.import_module("vllm_gr.ops.rec_constrained_topk")

    degree = 512
    wide_tokenizer = MagicMock()
    wide_tokenizer.convert_tokens_to_ids.side_effect = lambda values: [
        int(value) for value in values
    ]
    wide_tokenizer.get_vocab.return_value = {str(i): i for i in range(2000)}

    catalog = [["1", str(i), str(i)] for i in range(degree)]
    document = compile_relations_json(catalog)
    resource = ConstraintTableCompiler(wide_tokenizer, degree + 10).compile(document)
    assert resource.max_prefix1_degree == degree

    execution = TorchConstrainedTopKExecution(device="cpu")
    execution.load_tables(resource)

    real_bucketed = ops_module._bucketed_topk
    calls: list[Any] = []

    def spy(*args: Any, **kwargs: Any) -> Any:
        calls.append(args)
        return real_bucketed(*args, **kwargs)

    monkeypatch.setattr(ops_module, "_bucketed_topk", spy)

    # step 1: sequence_group [[[1, 0]]] shape [1, 1, 2]; s_a token 1 has
    # degree 512 s_b continuations, so width = 512 > 2*8 -> bucketed path.
    logits = torch.randn(1, degree + 10)
    seq = torch.tensor([[[1, 0]]], dtype=torch.int32)
    result = execution.run(logits, seq, torch.zeros(0), 1, top_k=8)

    assert calls, "expected _bucketed_topk to be invoked for the wide degree"
    assert tuple(result.top_tokens.shape) == (1, 8)
    assert result.top_tokens.dtype == torch.int32


def test_load_tables_validates_resource(tokenizer: MagicMock) -> None:
    """load_tables must reject an invalid directly-constructed resource."""
    from vllm_gr.constraints.compiler import ConstraintTableResource

    resource = _build_resource(tokenizer)
    invalid = ConstraintTableResource(
        first_token_ids=resource.first_token_ids,
        prefix1_offsets=resource.prefix1_offsets,
        prefix1_values=resource.prefix1_values,
        prefix1_pair_keys=resource.prefix1_pair_keys,
        prefix2_value_offsets=resource.prefix2_value_offsets,
        prefix2_values=resource.prefix2_values,
        max_prefix1_degree=1,  # derived degree is 2
        max_prefix2_degree=resource.max_prefix2_degree,
        vocab_size=resource.vocab_size,
    )
    execution = TorchConstrainedTopKExecution(device="cpu")
    with pytest.raises(ValueError, match="does not match"):
        execution.load_tables(invalid)


def test_run_rejects_wrong_output_row_count(
    tokenizer: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The adapter must reject operator output with the wrong row count."""
    ops_module = importlib.import_module("vllm_gr.ops.rec_constrained_topk")

    resource = _build_resource(tokenizer)
    execution = TorchConstrainedTopKExecution(device="cpu")
    execution.load_tables(resource)

    real_torch = ops_module.rec_constrained_topk_torch

    def bad_op(*args: Any, **kwargs: Any) -> Any:
        tokens, probs = real_torch(*args, **kwargs)
        return tokens[:1], probs[:1]

    monkeypatch.setattr(ops_module, "rec_constrained_topk_torch", bad_op)
    with pytest.raises(ValueError, match="expected"):
        execution.run(
            torch.randn(2, 20), torch.zeros(2, 1, 1, dtype=torch.int32), torch.zeros(0), 0, 2
        )


def test_run_rejects_non_contiguous_output(
    tokenizer: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The adapter must reject non-contiguous operator output."""
    ops_module = importlib.import_module("vllm_gr.ops.rec_constrained_topk")

    resource = _build_resource(tokenizer)
    execution = TorchConstrainedTopKExecution(device="cpu")
    execution.load_tables(resource)

    real_torch = ops_module.rec_constrained_topk_torch

    def noncontig_op(*args: Any, **kwargs: Any) -> Any:
        tokens, probs = real_torch(*args, **kwargs)
        return tokens.transpose(0, 1), probs.transpose(0, 1)

    monkeypatch.setattr(ops_module, "rec_constrained_topk_torch", noncontig_op)
    with pytest.raises(ValueError, match="contiguous"):
        execution.run(
            torch.randn(2, 20), torch.zeros(2, 1, 1, dtype=torch.int32), torch.zeros(0), 0, 2
        )


pytestmark = pytest.mark.cpu_test
