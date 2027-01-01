# mypy: disable-error-code="no-untyped-def,no-untyped-call"
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Independent selection and KV ownership checks shared by both platforms."""

from types import SimpleNamespace

import pytest
import torch

from vllm_gr.constraints.backend import ConstraintOutput
from vllm_gr.v1.beam.attention_pool import BeamAttentionPool
from vllm_gr.v1.beam.decision import LOCAL_DECISIONS, DecisionSync
from vllm_gr.v1.beam.dynamic_width import (
    DynamicBeamState,
    get_stage_pools,
    prune_stage_pools,
    reorder_stage_kv,
)


def context(batch: int, device: torch.device | str) -> SimpleNamespace:
    return SimpleNamespace(
        max_batch=batch,
        max_beams=4,
        max_decode_steps=3,
        registry=SimpleNamespace(num_active_sessions=0),
        pools=[
            BeamAttentionPool(batch, 4, 1, 3, 8, torch.device(device), torch.float16)
            for _ in range(2)
        ],
    )


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu_test)])
@pytest.mark.parametrize("batch", [1, 2, 4])
@pytest.mark.parametrize("source,target", [(4, 2), (2, 4), (3, 3)])
def test_request_local_kv_fanout(device, batch, source, target):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    ctx = context(batch, device)
    banks = get_stage_pools(ctx, source)
    before = []
    for layer, pool in enumerate(banks):
        pool.unshared_key.copy_(
            torch.arange(pool.unshared_key.numel(), device=device).reshape_as(pool.unshared_key)
            + layer * 10000
        )
        pool.unshared_value.copy_(-pool.unshared_key)
        before.append((pool.unshared_key.clone(), pool.unshared_value.clone()))
    parents = torch.tensor([[source - 1, 0, source - 1, 0][:target]] * batch, device=device)
    reorder_stage_kv(ctx, source, target, parents, 2)
    for layer, pool in enumerate(get_stage_pools(ctx, target)):
        for b in range(batch):
            for child, parent in enumerate(parents[b].tolist()):
                torch.testing.assert_close(
                    pool.unshared_key[b, child, :, :2],
                    before[layer][0][b, parent, :, :2],
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    pool.unshared_value[b, child, :, :2],
                    before[layer][1][b, parent, :, :2],
                    rtol=0,
                    atol=0,
                )


@pytest.mark.l1
def test_nonfinal_selection_reorders_request_local_kv():
    _check_nonfinal_selection()


@pytest.mark.l1
def test_decision_sync_requires_matching_tp_group():
    with pytest.raises(ValueError, match="matching TP group"):
        DecisionSync(2, None)
    with pytest.raises(ValueError, match="matching TP group"):
        DecisionSync(2, SimpleNamespace(world_size=4))


@pytest.mark.l1
def test_decision_broadcast_order():
    calls: list[int] = []

    def record(tensor, src):
        assert src == 0
        calls.append(tensor.item())

    group = SimpleNamespace(world_size=1, broadcast=record)
    tokens, parents, scores, flat, execute, reorder, completed, error = torch.arange(8)
    DecisionSync(1, group).prefill(sequence=tokens, scores=scores, error_code=error)
    assert not calls
    group.world_size = 2
    sync = DecisionSync(2, group)
    sync.prefill(sequence=tokens, scores=scores, error_code=error)
    assert calls == [0, 2, 7]
    calls.clear()
    sync.dynamic(tokens=tokens, parents=parents, scores=scores, error_code=error)
    assert calls == [0, 1, 2, 7]
    for final in (False, True):
        calls.clear()
        sync.fixed(
            final_decode=final,
            tokens=tokens,
            parents=parents,
            scores=scores,
            flat_indices=flat,
            execute=execute,
            reorder=reorder,
            next_completed=completed,
            error_code=error,
        )
        assert calls == ([4, 5, 6, 7] if final else list(range(8)))


@pytest.mark.l2
def test_rank_zero_parents_drive_history_and_kv_reorder():
    messages: list[torch.Tensor] = []

    def run(rank):
        def broadcast(tensor, src):
            assert src == 0
            if rank == 0:
                messages.append(tensor.clone())
            else:
                tensor.copy_(messages.pop(0))

        group = SimpleNamespace(world_size=2, broadcast=broadcast)
        _check_nonfinal_selection(DecisionSync(2, group), rank)

    run(0)
    run(1)
    assert not messages


def _check_nonfinal_selection(decision_sync=LOCAL_DECISIONS, rank=0):
    ctx = context(3, "cpu")  # Two active requests and one spare row.
    state = DynamicBeamState(ctx, batch_size=2, max_decode_steps=3, decision_sync=decision_sync)
    ids = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32) + 100 * rank
    scores = torch.tensor([[-1.0, -2.0], [-1.0, -3.0]])
    errors = torch.full((2,), rank, dtype=torch.int32)
    state.initialize(
        ConstraintOutput(ids, scores, torch.ones_like(ids, dtype=torch.bool)), 2, error_code=errors
    )
    assert errors.tolist() == [0, 0]

    # Tag each source beam by its first token and layer. The destination
    # sentinel must survive at all future positions and in the spare row.
    for layer, pool in enumerate(get_stage_pools(ctx, 2)):
        tags = torch.arange(1, 7).reshape(3, 2, 1, 1, 1) + 10 * layer + 100 * rank
        pool.unshared_key.copy_(tags)
        pool.unshared_value.copy_(-tags)
    target = get_stage_pools(ctx, 3)
    for pool in target:
        pool.unshared_key.fill_(99)
        pool.unshared_value.fill_(-99)

    tokens = torch.tensor([[11, 12], [21, 22], [31, 32], [41, 42]], dtype=torch.int32)
    local = torch.tensor([[-3.0, -8.0], [-1.0, -3.0], [-2.0, -4.0], [-1.0, -4.0]])
    if rank == 1:
        # Before broadcast this rank repeats the opposite parent in both requests.
        local = torch.tensor([[-1.0, -2.0], [-2.0, -9.0], [-1.0, -8.0], [-2.0, -3.0]])
    errors.fill_(rank)
    result = state.select(
        ConstraintOutput(tokens, local, torch.ones_like(tokens, dtype=torch.bool)),
        input_width=2,
        output_width=3,
        stage_index=1,
        is_last=False,
        error_code=errors,
    )
    assert errors.tolist() == [0, 0]

    # Cumulative scores are [-4, -9, -3, -5] and [-3, -5, -4, -7].
    # Within each request the three winners are grouped by parent.
    assert result["out_sequence"].tolist() == [
        [[1, 11], [2, 21], [2, 22]],
        [[3, 31], [3, 32], [4, 41]],
    ]
    assert result["out_log_probs"].tolist() == [[-4, -3, -5], [-3, -5, -4]]
    assert result["out_token_index"].tolist() == [[0, 1, 1], [2, 2, 3]]
    assert result["out_parent_history"][:, :, 1].tolist() == [[0, 1, 1], [0, 0, 1]]
    inherited = torch.tensor([[1, 2, 2], [3, 3, 4]])
    for layer, pool in enumerate(target):
        expected = torch.full_like(pool.unshared_key, 99)
        expected[:2, :, :, 0, :] = inherited[:, :, None, None] + 10 * layer + 100 * rank
        assert torch.equal(pool.unshared_key, expected)
        assert torch.equal(pool.unshared_value, -expected)


@pytest.mark.l1
def test_bank_pruning_releases_only_uncaptured_widths():
    ctx = context(2, "cpu")
    retained = get_stage_pools(ctx, 2)
    get_stage_pools(ctx, 3)
    assert prune_stage_pools(ctx, (2,)) == (3,)
    assert set(ctx._beam_width_pools) == {2}
    assert get_stage_pools(ctx, 2) is retained
    # The capacity bank is never released by pruning.
    assert get_stage_pools(ctx, 4) is ctx.pools


@pytest.mark.l1
def test_pruning_rejects_active_sessions():
    ctx = context(2, "cpu")
    ctx.registry.num_active_sessions = 1
    with pytest.raises(RuntimeError, match="active"):
        prune_stage_pools(ctx, ())


def test_widening_keeps_multiple_winners_from_one_parent():
    ctx = context(2, "cpu")
    state = DynamicBeamState(ctx, 2, 2)
    state.initialize(
        ConstraintOutput(
            torch.tensor([[1], [9]], dtype=torch.int32),
            torch.tensor([[-0.1], [-0.2]]),
            torch.ones((2, 1), dtype=torch.bool),
        ),
        1,
    )
    tokens = torch.tensor([[2, 3, 4, 5], [12, 13, 14, 15]], dtype=torch.int32)
    local = torch.tensor([[-0.1, -0.2, -0.3, -0.4], [-0.4, -0.3, -0.2, -0.1]])
    result = state.select(
        ConstraintOutput(tokens, local, torch.ones_like(tokens, dtype=torch.bool)),
        1,
        4,
        1,
        is_last=True,
        result_width=3,
    )
    assert state.sequence.shape == (2, 4, 2)
    assert result["out_sequence"].tolist() == [
        [[1, 2], [1, 3], [1, 4]],
        [[9, 15], [9, 14], [9, 13]],
    ]
    assert result["out_token_index"].tolist() == [[0, 0, 0], [1, 1, 1]]
    torch.testing.assert_close(
        result["out_log_probs"], torch.tensor([[-0.2, -0.3, -0.4], [-0.3, -0.4, -0.5]])
    )


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu_test)])
def test_decode_branch_candidates_are_independent_from_retained_widths(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    ctx = context(1, device)
    state = DynamicBeamState(ctx, 1, 2)
    state.initialize(
        ConstraintOutput(
            torch.tensor([[12, 14]], dtype=torch.int32, device=device),
            torch.tensor([[-0.1, -0.2]], device=device),
            torch.ones((1, 2), dtype=torch.bool, device=device),
        ),
        2,
    )
    assert state.sequence[:, :, 0].tolist() == [[12, 14]]

    result = state.select(
        ConstraintOutput(
            torch.tensor([[21, 22], [31, 32]], dtype=torch.int32, device=device),
            torch.tensor([[-0.1, -0.2], [-0.3, -0.4]], device=device),
            torch.ones((2, 2), dtype=torch.bool, device=device),
        ),
        input_width=2,
        output_width=4,
        stage_index=1,
        is_last=True,
    )
    assert result["out_sequence"].shape == (1, 4, 2)


def test_initialize_treats_non_finite_scores_as_invalid():
    ctx = context(2, "cpu")
    state = DynamicBeamState(ctx, 2, 2)
    state.initialize(
        ConstraintOutput(
            torch.tensor([[1], [9]], dtype=torch.int32),
            torch.tensor([[float("nan")], [float("inf")]]),
            torch.ones((2, 1), dtype=torch.bool),
        ),
        1,
    )
    assert state.scores.tolist() == [[float("-inf")], [float("-inf")]]
    assert state.sequence[:, :, 0].tolist() == [[0], [0]]


def test_select_never_promotes_non_finite_candidates():
    """NaN sorts above every finite value in torch.topk and must not win."""
    ctx = context(1, "cpu")
    state = DynamicBeamState(ctx, 1, 2)
    state.initialize(
        ConstraintOutput(
            torch.tensor([[1]], dtype=torch.int32),
            torch.tensor([[-1.0]]),
            torch.ones((1, 1), dtype=torch.bool),
        ),
        1,
    )
    candidates = ConstraintOutput(
        torch.tensor([[2, 3, 4, 5]], dtype=torch.int32),
        torch.tensor([[float("nan"), float("inf"), -0.4, -0.5]]),
        torch.ones((1, 4), dtype=torch.bool),
    )
    result = state.select(candidates, 1, 2, 1, is_last=True, result_width=2)
    assert result["out_token_ids"].tolist() == [[4, 5]]
    torch.testing.assert_close(
        result["out_log_probs"], torch.tensor([[-1.4, -1.5]]), rtol=0, atol=1e-6
    )


def test_select_ignores_non_finite_parent_scores_per_batch():
    """NaN/+Inf parents must not eliminate another request's finite winner."""
    ctx = context(3, "cpu")
    state = DynamicBeamState(ctx, 3, 2)
    state.initialize(
        ConstraintOutput(
            torch.tensor([[1], [9], [5]], dtype=torch.int32),
            torch.tensor([[-1.0], [-1.0], [-1.0]]),
            torch.ones((3, 1), dtype=torch.bool),
        ),
        1,
    )
    state.scores[0, 0] = float("nan")
    state.scores[1, 0] = float("inf")
    candidates = ConstraintOutput(
        torch.tensor([[2], [3], [4]], dtype=torch.int32),
        torch.tensor([[0.0], [0.0], [-0.5]]),
        torch.ones((3, 1), dtype=torch.bool),
    )
    result = state.select(candidates, 1, 1, 1, is_last=True)
    assert result["out_token_ids"].tolist() == [[0], [0], [4]]
    torch.testing.assert_close(
        result["out_log_probs"],
        torch.tensor([[float("-inf")], [float("-inf")], [-1.5]]),
        rtol=0,
        atol=1e-6,
    )
    assert not torch.isnan(result["out_log_probs"]).any()


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("returned", [1, 2])
def test_gpu_single_step_packing_filters_before_return_limit(bad, returned):
    from vllm_gr.v1.worker.cuda.gpu_dynamic_beam import GPUDynamicBeam

    adapter = GPUDynamicBeam.__new__(GPUDynamicBeam)
    adapter.state = DynamicBeamState(context(1, "cpu"), 1, 1)
    adapter.state.initialize(
        ConstraintOutput(
            torch.tensor([[11, 12]], dtype=torch.int32),
            torch.tensor([[bad, -0.2]], dtype=torch.float32),
            torch.ones((1, 2), dtype=torch.bool),
        ),
        2,
    )
    output = SimpleNamespace(
        options=SimpleNamespace(num_return_sequences=returned),
        layout=SimpleNamespace(
            steps=1, width=returned, row_stride=6, member_stride=1 + 6 * returned
        ),
        device=torch.zeros(4 + 6 * returned, dtype=torch.int32),
    )
    adapter.pack_final(output)
    assert output.device[3].item() == 1
    assert output.device[4].item() == 12
    assert output.device[6:7].view(torch.float32).item() == pytest.approx(-0.2)


pytestmark = pytest.mark.cpu_test
