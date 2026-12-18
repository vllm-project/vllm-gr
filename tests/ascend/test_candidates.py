# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host oracles for the Ascend candidate and stage projection contracts."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch

from vllm_gr.constraints.artifact_compiler import ConstraintTableArtifactCompiler
from vllm_gr.constraints.backend import (
    INVALID_LOGIT,
    BackendState,
    ConstraintMetadata,
    HostRoots,
    SelectionRequest,
)
from vllm_gr.constraints.json_compiler import compile_relations_json
from vllm_gr.platforms.npu.backend.beam.candidates import (
    select_sid_stage_candidates,
    select_unconstrained_candidates,
)
from vllm_gr.platforms.npu.backend.beam.constraints import (
    AscendConstraintBackend,
    npu_trie_arrays,
)
from vllm_gr.platforms.npu.backend.beam.projection import (
    StageProjection,
    build_sid_stage_vocab,
)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_unconstrained_candidates_normalize_over_full_finite_vocab() -> None:
    logits = torch.tensor([[1.0, 3.0, 3.0, -2.0, float("nan")], [float("inf")] * 5])
    result = select_unconstrained_candidates(logits, torch.tensor([0.0, 1.0]), 6)
    assert result.token_ids.tolist() == [[1, 2, 0, 3, 0, 0], [0] * 6]
    assert result.valid_mask.tolist() == [[True] * 4 + [False] * 2, [False] * 6]
    expected = logits[0, :4].log_softmax(dim=-1)
    torch.testing.assert_close(result.logprobs[0, :4], expected[torch.tensor([1, 2, 0, 3])])
    assert torch.isneginf(result.logprobs[~result.valid_mask]).all()


@pytest.mark.parametrize("temperature", [1e-40, 3e38])  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_unconstrained_extreme_temperatures_keep_finite_maximum(temperature: float) -> None:
    logits = torch.tensor([[2.0, 1.0, 2.0, -3e38]], dtype=torch.float32)
    result = select_unconstrained_candidates(logits, torch.tensor([temperature]), 4)
    assert result.token_ids[0, :2].tolist() == [0, 2]
    assert result.valid_mask[0, :2].all()
    assert torch.isfinite(result.logprobs[0, :2]).all()


class _SIDTokenizer:
    def get_vocab(self) -> dict[str, int]:
        return {
            "<s_a_8>": 11,
            "<s_a_1>": 6,
            "<s_b_0>": 2,
            "<s_c_0>": 4,
            "<s_c_1>": 8,
            "<s_c_2>": 3,
            "other": 9,
        }


@pytest.mark.parametrize(  # type: ignore[misc]
    "scale,soft_cap", [(1.0, None), (2.0, None), (1.0, 2.0), (0.5, 2.0)]
)
@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_sid_stage_projection_and_full_logits_match_without_padding_mass(
    scale: float, soft_cap: float | None
) -> None:
    vocab = build_sid_stage_vocab(_SIDTokenizer(), 16, "cpu")
    assert [ids.tolist() for ids in vocab.stage_token_ids] == [[6, 11], [2], [3, 4, 8]]
    weight = torch.randn(16, 4, generator=torch.Generator().manual_seed(557))
    bias = torch.randn(16, generator=torch.Generator().manual_seed(17))
    hidden = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    model = cast(
        torch.nn.Module,
        SimpleNamespace(
            lm_head=SimpleNamespace(weight=weight, bias=bias),
            logits_processor=SimpleNamespace(scale=scale, soft_cap=soft_cap, head_dtype=None),
        ),
    )
    projection = StageProjection.from_model(model, vocab)
    full = torch.nn.functional.linear(hidden, weight, bias)
    if soft_cap is not None:
        full = torch.tanh(full / soft_cap) * soft_cap
    full *= scale
    for stage, ids in enumerate(vocab.stage_token_ids):
        compact = projection.compute_logits(hidden, stage)
        torch.testing.assert_close(compact[:, : ids.numel()], full.index_select(1, ids))
        assert torch.isneginf(compact[:, ids.numel() :]).all()
        temps = torch.ones(2)
        full_result = select_sid_stage_candidates(full, temps, 4, stage, vocab)
        # Padding is deliberately large to prove it is not normalized.
        compact[:, ids.numel() :] = 1000
        compact_result = select_sid_stage_candidates(
            compact, temps, 4, stage, vocab, compact_logits=True
        )
        torch.testing.assert_close(full_result.token_ids, compact_result.token_ids)
        torch.testing.assert_close(full_result.valid_mask, compact_result.valid_mask)
        torch.testing.assert_close(full_result.logprobs, compact_result.logprobs)
    # Equal logits in stage C are sorted by global token ID.
    tied = select_sid_stage_candidates(torch.zeros(1, 16), torch.ones(1), 4, 2, vocab)
    assert tied.token_ids.tolist() == [[3, 4, 8, 0]]


_ROOTS = [
    [(11, 7, 101), (11, 7, 211), (53, 137, 221)],
    [(11, 7, 0), (11, 7, 451), (237, 399, 499)],
    [(11, 6, 7), (33, 21, 501)],
]


class _TableTokenizer:
    def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]:
        return [int(token) for token in tokens]


def _table() -> Any:
    return ConstraintTableArtifactCompiler(
        _TableTokenizer(), 512, tokenizer_digest="sha256:" + "b" * 64
    ).compile_tries(
        [
            compile_relations_json([[str(token) for token in triple] for triple in root])
            for root in _ROOTS
        ]
    )


def _allowed_ids(root: int, prefix: list[int], step: int) -> list[int]:
    return sorted(
        {triple[step] for triple in _ROOTS[root] if triple[:step] == tuple(prefix[:step])}
    )


def _fused_candidate_set_op(
    logits: torch.Tensor,
    sequence_group: torch.Tensor,
    first_token_ids: torch.Tensor,
    offsets1: torch.Tensor,
    values1: torch.Tensor,
    pair_keys: torch.Tensor,
    offsets2: torch.Tensor,
    values2: torch.Tensor,
    temperatures: torch.Tensor,
    step: int,
    top_k: int,
    max_prefix1_degree: int,
    max_prefix2_degree: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stand-in for native ABI, independently enumerating each legal bucket."""
    del max_prefix1_degree, max_prefix2_degree
    assert logits.dtype == torch.float32  # BF16 input must be widened.
    token_ids = torch.full((logits.shape[0], top_k), -1, dtype=torch.int32)
    logprobs = torch.full((logits.shape[0], top_k), INVALID_LOGIT, dtype=torch.float32)
    for row, prefix in enumerate(sequence_group[:, 0].tolist()):
        if step == 0:
            candidates = first_token_ids.tolist()
        elif step == 1:
            candidates = (
                values1[int(offsets1[prefix[0]]) : int(offsets1[prefix[0] + 1])].tolist()
                if 0 <= prefix[0] < logits.shape[1]
                else []
            )
        else:
            key = prefix[0] * logits.shape[1] + prefix[1]
            key_list = pair_keys.tolist()
            if (
                0 <= prefix[0] < logits.shape[1]
                and 0 <= prefix[1] < logits.shape[1]
                and key in key_list
            ):
                index = key_list.index(key)
                candidates = values2[int(offsets2[index]) : int(offsets2[index + 1])].tolist()
            else:
                candidates = []
        if candidates:
            temp = float(temperatures[0 if temperatures.numel() == 1 else row]) or 1.0
            scores = (logits[row, candidates] / temp).log_softmax(dim=-1)
            order = torch.argsort(scores, descending=True, stable=True)[:top_k]
            count = order.numel()
            token_ids[row, :count] = torch.tensor(candidates, dtype=torch.int32)[order]
            logprobs[row, :count] = scores[order]
    return token_ids, logprobs


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_root_rebasing_keeps_artifact_immutable() -> None:
    table = _table()
    before = tuple(getattr(table, name).tobytes() for name in table.tensor_names)
    for root, triples in enumerate(_ROOTS):
        first, offsets1, values1, keys, offsets2, values2 = npu_trie_arrays(table, root)
        assert first.tolist() == sorted({triple[0] for triple in triples})
        assert offsets1[0] == offsets2[0] == 0
        assert offsets1[-1] == values1.size == keys.size
        assert offsets2[-1] == values2.size
        assert np.all(keys < table.metadata.vocab_size**2)
    assert tuple(getattr(table, name).tobytes() for name in table.tensor_names) == before


@pytest.mark.parametrize("compact", [False, True])  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_constraint_profile_widens_full_decode_batch(compact: bool) -> None:
    from vllm_gr.config import GRConfig
    from vllm_gr.platforms.npu.backend.beam.warmup import _profile_constraint_selection

    calls = []

    def observe(logits: torch.Tensor, *args: Any) -> tuple[torch.Tensor, torch.Tensor]:
        calls.append((logits.shape, logits.dtype))
        return _fused_candidate_set_op(logits, *args)

    device = torch.device("cpu")
    backend = AscendConstraintBackend(_table(), device=device, max_top_k=4, max_rows=16, op=observe)
    backend.prepare_stage_vocab(compact)
    if compact:
        model = SimpleNamespace(
            lm_head=torch.nn.Linear(2, 512, bias=False, dtype=torch.bfloat16),
            logits_processor=SimpleNamespace(scale=1.0, soft_cap=None),
        )
        backend.refresh_stage_projection(cast(Any, model))
    calls.clear()
    runner = SimpleNamespace(
        device=device,
        beam_execution=SimpleNamespace(gr_config=GRConfig(beam_max_width=4)),
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(
                head_dtype=None, dtype=torch.bfloat16, get_vocab_size=lambda: 512
            )
        ),
    )
    _profile_constraint_selection(runner, backend)
    expected = [((16, 512), torch.float32)]
    if compact:
        expected.append(((16, 128), torch.float32))
    assert calls == expected
    backend.close()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_wider_trie_reload_keeps_active_projection_on_allocation_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("vllm")
    from vllm_gr.platforms.npu.backend.beam.runner import prepare_constraint_backend
    from vllm_gr.v1.worker import hot_update

    device = torch.device("cpu")
    model = SimpleNamespace(
        lm_head=torch.nn.Linear(2, 512, bias=False, dtype=torch.bfloat16),
        logits_processor=SimpleNamespace(scale=1.0, soft_cap=None),
    )
    runner = SimpleNamespace(device=device, get_model=lambda: model)

    def backend(size: int) -> AscendConstraintBackend:
        table = ConstraintTableArtifactCompiler(
            _TableTokenizer(), 512, tokenizer_digest="sha256:" + "b" * 64
        ).compile_tries([compile_relations_json([[str(i), "7", "9"] for i in range(size)])])
        return AscendConstraintBackend(
            table, device=device, max_top_k=4, max_rows=16, op=_fused_candidate_set_op
        )

    tables = hot_update.versioned_constraint_table(
        runner,
        backend(4),
        prepare_backend=lambda r, b: prepare_constraint_backend(r, b, stage_lm_head=True),
    )
    assert tables.get().stage_projection.vocab_size == 128
    replacement = backend(128)
    monkeypatch.setattr(hot_update, "_load_trie", lambda *_: replacement)
    active = tables.reload("wider", "v2")
    assert active.stage_projection.vocab_size == 256

    def out_of_memory(*args: Any) -> None:
        raise torch.OutOfMemoryError("projection allocation failed")

    replacement = backend(256)
    monkeypatch.setattr(replacement, "refresh_stage_projection", out_of_memory)
    with pytest.raises(torch.OutOfMemoryError, match="projection allocation"):
        tables.reload("too-large", "v3")
    assert replacement.state is BackendState.CLOSED
    assert tables.get() is active and tables.version == "v2"
    logits = active.stage_projection.compute_logits(torch.ones(1, 2, dtype=torch.bfloat16), 0)
    metadata = ConstraintMetadata(torch.zeros(1, 3, dtype=torch.int32), torch.ones(1), 0, 4)
    assert active.select_for_rows(logits, metadata, (0,)).valid_mask.all()

    replacement = backend(384)
    assert tables.reload("full", "v4").stage_projection is None
    tables.close()


@pytest.mark.parametrize("compact", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize("step", [0, 1, 2])  # type: ignore[misc]
@pytest.mark.parametrize("broadcast_temperature", [False, True])  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_mixed_tries_match_legal_set_oracle_in_physical_row_order(
    compact: bool, step: int, broadcast_temperature: bool
) -> None:
    calls: list[int] = []

    def observed(*args: Any) -> tuple[torch.Tensor, torch.Tensor]:
        calls.append(args[0].shape[0])
        return _fused_candidate_set_op(*args)

    backend = AscendConstraintBackend(
        _table(),
        device=torch.device("cpu"),
        max_top_k=4,
        max_rows=16,
        op=observed,
    )
    full_bytes = backend.info.device_memory_bytes
    assert backend.stage_vocab is None
    backend.prepare_stage_vocab(compact)
    assert backend.state is BackendState.READY
    assert (backend.stage_vocab is not None) is compact
    assert (backend.info.device_memory_bytes > full_bytes) is compact
    assert backend._build_stage_vocab is None
    calls.clear()  # Exclude the startup readiness probe from routing assertions.
    roots = (1, 1, 0, 2, 2, 1)
    prefixes = torch.tensor(
        [[11, 7, 0], [237, 399, 0], [11, 7, 0], [11, 6, 0], [33, 21, 0], [555, 7, 0]],
        dtype=torch.int32,
    )
    temperatures = torch.tensor([2.0] if broadcast_temperature else [0.0, 2.0, 0.5, 1.0, 3.0, 1.0])
    full = torch.randn(6, 512, generator=torch.Generator().manual_seed(913)).bfloat16()
    vocab = backend.stage_vocab
    logits = full
    if compact:
        assert vocab is not None
        ids = vocab.stage_token_ids[step]
        logits = torch.nn.functional.pad(
            full.index_select(1, ids), (0, vocab.vocab_size - ids.numel()), value=1000
        )
    metadata = ConstraintMetadata(
        prefixes, temperatures, step, 4, torch.tensor(roots, dtype=torch.int32)
    )
    try:
        output = backend.select_for_rows(logits, metadata, roots)
        assert calls == [2, 1, 2, 1]
        request_output = backend.select_request(
            logits, SelectionRequest(prefixes, temperatures, step, 4, HostRoots(roots))
        )
        torch.testing.assert_close(output.token_ids, request_output.token_ids)
        torch.testing.assert_close(output.logprobs, request_output.logprobs)
        torch.testing.assert_close(output.valid_mask, request_output.valid_mask)
        checked = backend.select(logits, metadata)
        torch.testing.assert_close(output.token_ids, checked.token_ids)
        torch.testing.assert_close(output.logprobs, checked.logprobs)
        torch.testing.assert_close(output.valid_mask, checked.valid_mask)
        for row, root in enumerate(roots):
            ids = _allowed_ids(root, prefixes[row].tolist(), step)
            assert output.valid_mask[row].sum().item() == len(ids)
            if not ids:
                continue
            temp = float(temperatures[0 if broadcast_temperature else row]) or 1.0
            scores = (full[row, ids].float() / temp).log_softmax(dim=-1)
            order = torch.argsort(scores, descending=True, stable=True)
            assert output.token_ids[row, : len(ids)].tolist() == [ids[i] for i in order]
            torch.testing.assert_close(output.logprobs[row, : len(ids)], scores[order])
    finally:
        backend.close()
    assert backend.state is BackendState.CLOSED


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_host_routing_ignores_device_root_metadata() -> None:
    backend = AscendConstraintBackend(
        _table(),
        device=torch.device("cpu"),
        max_top_k=3,
        max_rows=2,
        op=_fused_candidate_set_op,
    )
    backend.prepare_stage_vocab(False)
    metadata = ConstraintMetadata(
        torch.tensor([[11, 7, 0]] * 2, dtype=torch.int32),
        torch.ones(2),
        2,
        3,
        cast(torch.Tensor, object()),
    )
    try:
        output = backend.select_for_rows(torch.zeros(2, 512), metadata, (0, 1))
        assert output.token_ids[0, output.valid_mask[0]].tolist() == [101, 211]
        assert output.token_ids[1, output.valid_mask[1]].tolist() == [0, 451]
    finally:
        backend.close()


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])  # type: ignore[misc]
@pytest.mark.parametrize("k", [1, 4])  # type: ignore[misc]
def test_real_constraint_backend_matches_legal_set_oracle(dtype: torch.dtype, k: int) -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("No usable Ascend NPU")

    device = torch.device("npu:0")
    backend = AscendConstraintBackend(_table(), device=device, max_top_k=4, max_rows=2, dtype=dtype)
    prefixes = torch.tensor([[11, 7, 0], [11, 7, 0]], dtype=torch.int32)
    temperatures = torch.tensor([0.5, 1.0])
    row = torch.arange(512, dtype=torch.float32) / 64
    logits = torch.stack((row, -row)).to(dtype)
    roots = (0, 1)
    try:
        backend.prepare_stage_vocab(False)
        for step in range(3):
            result = backend.select_for_rows(
                logits.to(device),
                ConstraintMetadata(
                    prefixes.to(device),
                    temperatures.to(device),
                    step,
                    k,
                    torch.tensor(roots, dtype=torch.int32, device=device),
                ),
                roots,
            )
            for i, root in enumerate(roots):
                ids = _allowed_ids(root, prefixes[i].tolist(), step)
                scores = (logits[i, ids].float() / temperatures[i]).log_softmax(dim=-1)
                order = scores.argsort(descending=True)[:k]
                count = len(order)
                assert result.valid_mask[i].sum().item() == count
                assert result.token_ids[i, :count].tolist() == [ids[j] for j in order]
                torch.testing.assert_close(
                    result.logprobs[i, :count].cpu(), scores[order], atol=2e-3, rtol=2e-3
                )
    finally:
        backend.close()
