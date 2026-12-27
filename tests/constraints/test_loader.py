# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import cast
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from tests.constraints.test_table import make_table
from vllm_gr.config import ConstraintBackendKind, ConstraintTableSpec
from vllm_gr.constraints import loader, readiness
from vllm_gr.constraints.artifact import save_constraint_table_artifact
from vllm_gr.constraints.backend import INVALID_LOGIT
from vllm_gr.constraints.table import ConstraintTable
from vllm_gr.constraints.validity import (
    constraint_candidate_counts,
    valid_mask_from_counts,
)
from vllm_gr.ops.rec_constrained_topk import rec_constrained_topk_torch
from vllm_gr.platforms.npu.candidates import AscendConstraintBackend


def _config(path: Path, digest: str, **overrides: object) -> ConstraintTableSpec:
    values: dict[str, object] = {
        "enabled": True,
        "backend": ConstraintBackendKind.CPU,
        "path": str(path),
        "max_top_k": 4,
        "artifact_digest": digest,
        "tokenizer_digest": "sha256:" + "b" * 64,
    }
    values.update(overrides)
    return ConstraintTableSpec(**values)


def test_disabled_loader_returns_before_validation_or_io(monkeypatch: pytest.MonkeyPatch) -> None:
    config = ConstraintTableSpec(max_top_k=1, enabled=False)
    monkeypatch.setattr(
        loader,
        "load_constraint_table_artifact",
        lambda *args, **kwargs: pytest.fail("Artifact I/O must not run"),
    )
    assert (
        loader.load_constraint_backend(
            config,
            device="not a device",
            vocab_size=-1,
            dtype=torch.int64,
            max_rows=0,
        )
        is None
    )


def test_cpu_loader_constructs_info_from_canonical_artifact(tmp_path: Path) -> None:
    path = tmp_path / "table.safetensors"
    digest = save_constraint_table_artifact(make_table(), path)
    backend = loader.load_constraint_backend(
        _config(path, digest),
        device=torch.device("cpu"),
        vocab_size=6,
        dtype=torch.float32,
        max_rows=7,
    )
    assert backend is not None
    assert backend.info.backend is ConstraintBackendKind.CPU
    assert backend.info.host_memory_bytes == make_table().total_bytes
    assert backend.info.device_memory_bytes == 0
    assert backend.info.max_rows == 7


@pytest.mark.parametrize(
    ("backend", "limit"),
    [(ConstraintBackendKind.CUDA, 1024), (ConstraintBackendKind.PLATFORM, 256)],
)
def test_top_k_limit_fails_before_artifact_io(
    monkeypatch: pytest.MonkeyPatch, backend: ConstraintBackendKind, limit: int
) -> None:
    device = torch.device("cuda")
    if backend is ConstraintBackendKind.PLATFORM:
        from vllm_gr.platforms.npu.gr_platform import AscendGRPlatform

        monkeypatch.setattr("vllm_gr.platforms.get_current_gr_platform", AscendGRPlatform)
        device = Mock(spec=torch.device, type="npu")

    config = ConstraintTableSpec(
        enabled=True,
        backend=backend,
        path="/does/not/exist",
        artifact_digest="sha256:" + "a" * 64,
        tokenizer_digest="sha256:" + "b" * 64,
        max_top_k=limit + 1,
    )
    monkeypatch.setattr(
        loader,
        "load_constraint_table_artifact",
        lambda *args, **kwargs: pytest.fail("Artifact I/O must not run"),
    )
    with pytest.raises(ValueError, match=str(limit)):
        loader.load_constraint_backend(
            config,
            device=device,
            vocab_size=6,
            dtype=torch.float16,
            max_rows=2,
        )


def test_unique_storage_memory_is_deduplicated() -> None:
    base = torch.zeros(16, dtype=torch.int32)
    other = torch.zeros(3, dtype=torch.int64)
    tensors = {"base": base, "view": base[2:8], "other": other}
    assert loader._unique_storage_bytes(tensors) == (  # noqa: SLF001
        base.untyped_storage().nbytes() + other.untyped_storage().nbytes()
    )


def _readiness_backend(
    op: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    *,
    table: ConstraintTable,
    top_k: int,
    dtype: torch.dtype = torch.float32,
) -> AscendConstraintBackend:
    return AscendConstraintBackend(
        table,
        device=torch.device("cpu"),
        max_top_k=top_k,
        max_rows=2,
        dtype=dtype,
        op=op,
    )


def _fused_candidate_set_op(*args: object) -> tuple[torch.Tensor, torch.Tensor]:
    """Simulate the fused NPU operator: torch selection, candidate-set scoring.

    NPU readiness validates the fused operator's established candidate-set
    normalization domain.  Readiness cases keep every legal candidate within
    the Top-K slots, so the candidate set equals the valid selected slots.
    """
    tokens, _ = rec_constrained_topk_torch(*args)
    logits = cast(torch.Tensor, args[0])
    temperatures = cast(torch.Tensor, args[8])
    prefix1_offsets = cast(torch.Tensor, args[3])
    current_step = int(cast(int, args[9]))
    top_k = int(cast(int, args[10]))
    counts = constraint_candidate_counts(
        cast(torch.Tensor, args[1]),
        cast(torch.Tensor, args[2]),
        prefix1_offsets,
        cast(torch.Tensor, args[5]),
        cast(torch.Tensor, args[6]),
        current_step=current_step,
        vocab_size=int(prefix1_offsets.numel()) - 1,
    )
    valid = valid_mask_from_counts(counts, top_k)
    divisor = torch.where(
        temperatures == 0,
        torch.ones_like(temperatures),
        temperatures,
    ).reshape(-1, 1)
    scores = logits.float().gather(1, tokens.to(torch.long).clamp(0, logits.shape[1] - 1)) / divisor
    scores = torch.where(torch.isnan(scores), torch.full_like(scores, float("-inf")), scores)
    log_denominators = torch.logsumexp(
        torch.where(valid, scores, torch.full_like(scores, float("-inf"))),
        dim=1,
        keepdim=True,
    )
    logprobs = torch.where(
        valid,
        scores - log_denominators,
        torch.full_like(scores, INVALID_LOGIT),
    )
    return tokens.to(torch.int32), logprobs.contiguous()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_readiness_accepts_normalized_reference_at_top_k_256(
    dtype: torch.dtype,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    table = make_table(first_token_ids=np.asarray([1, 3, 4], dtype=np.int32))

    monkeypatch.setattr(readiness, "synchronize", lambda device: None)
    backend = _readiness_backend(_fused_candidate_set_op, table=table, top_k=256, dtype=dtype)
    backend.close()


@pytest.mark.parametrize("failure_mode", ["raw", "ignore_temperature", "top_k_normalized"])
def test_readiness_rejects_unnormalized_logprobs(
    failure_mode: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    table = make_table(first_token_ids=np.asarray([1, 3, 4], dtype=np.int32))

    def broken_op(*args: object) -> tuple[torch.Tensor, torch.Tensor]:
        if failure_mode == "ignore_temperature":
            modified = list(args)
            temperatures = modified[8]
            assert isinstance(temperatures, torch.Tensor)
            modified[8] = torch.ones_like(temperatures)
            tokens, logprobs = rec_constrained_topk_torch(*modified)
            return tokens.to(torch.int32), logprobs

        tokens, _ = rec_constrained_topk_torch(*args)
        logits = args[0]
        assert isinstance(logits, torch.Tensor)
        selected_logits = logits.gather(1, tokens.to(torch.long)).float()
        sequence_group = args[1]
        current_step = args[9]
        top_k = args[10]
        assert isinstance(sequence_group, torch.Tensor)
        assert isinstance(current_step, int)
        assert isinstance(top_k, int)
        counts = constraint_candidate_counts(
            sequence_group,
            cast(torch.Tensor, args[2]),
            cast(torch.Tensor, args[3]),
            cast(torch.Tensor, args[5]),
            cast(torch.Tensor, args[6]),
            current_step=current_step,
            vocab_size=table.metadata.vocab_size,
        )
        valid = valid_mask_from_counts(counts, top_k)
        if failure_mode == "raw":
            logprobs = torch.where(
                valid,
                selected_logits,
                torch.full_like(selected_logits, INVALID_LOGIT),
            )
        else:
            temperatures = args[8]
            assert isinstance(temperatures, torch.Tensor)
            temperatures = temperatures.reshape(-1, 1)
            temperatures = torch.where(
                temperatures == 0,
                torch.ones_like(temperatures),
                temperatures,
            )
            selected_scores = (selected_logits / temperatures).masked_fill(~valid, float("-inf"))
            logprobs = selected_scores - torch.logsumexp(selected_scores, dim=1, keepdim=True)
            logprobs = torch.where(
                valid,
                logprobs,
                torch.full_like(logprobs, INVALID_LOGIT),
            )
        return tokens.to(torch.int32), logprobs.contiguous()

    monkeypatch.setattr(readiness, "synchronize", lambda device: None)
    with pytest.raises(RuntimeError, match="normalized reference"):
        _readiness_backend(broken_op, table=table, top_k=2)


@pytest.mark.parametrize("failed_step", [0, 1, 2])
def test_readiness_failure_closes_backend_and_preserves_exception(
    failed_step: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    table = make_table()
    error = RuntimeError(f"step {failed_step} launch failed")

    def op(*args: object) -> tuple[torch.Tensor, torch.Tensor]:
        if args[9] == failed_step:
            raise error
        return _fused_candidate_set_op(*args)

    monkeypatch.setattr(readiness, "synchronize", lambda device: None)
    closed = []
    original_close = AscendConstraintBackend.close

    def close(backend: AscendConstraintBackend) -> None:
        original_close(backend)
        closed.append(backend)

    monkeypatch.setattr(AscendConstraintBackend, "close", close)
    with pytest.raises(RuntimeError) as raised:
        _readiness_backend(op, table=table, top_k=2)
    assert raised.value is error
    assert len(closed) == 1
    assert not closed[0]._root_tables  # noqa: SLF001


pytestmark = pytest.mark.cpu_test
