# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host coverage for shared CUDA projection eligibility and planning."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from vllm import envs
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)

from tests.helpers.gr_config import engine_config
from vllm_gr.constraints.cuda_backend import CUDAConstraintBackend
from vllm_gr.v1.worker.cuda.head_projection import (
    ProjectionSliceWorkspace,
    close_head_slice_workspace,
    eligible_head,
    head_slice_plan,
)
from vllm_gr.v1.worker.cuda.streaming_constrained_head import StreamingConstrainedHead

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def plain_head(weight: torch.Tensor) -> Any:
    """Use the production embedding method without initializing distributed groups."""
    head = VocabParallelEmbedding.__new__(VocabParallelEmbedding)
    torch.nn.Module.__init__(head)
    head.weight = torch.nn.Parameter(weight, requires_grad=False)
    head.quant_method = UnquantizedEmbeddingMethod()
    return head


def test_shared_slice_budget_includes_legal_candidates() -> None:
    rows, vocab, itemsize = 1024, 65536, 2
    budget = rows * 16384 * itemsize
    assert head_slice_plan(rows, vocab, itemsize, 16384, 1024, budget) == (True, 16384)
    assert head_slice_plan(rows, vocab, itemsize, 16384, 1024, budget, extra_bytes_per_row=512) == (
        False,
        0,
    )
    assert head_slice_plan(
        rows, vocab, itemsize, 32768, 1024, budget + rows * 512, extra_bytes_per_row=512
    ) == (True, 16384)


def test_explicit_width_can_fit_a_medium_constraint_window() -> None:
    kwargs = {"alignment": 2048, "extra_bytes_per_row": 8192 * 2 + 8}
    assert head_slice_plan(1024, 24576, 2, -1, 1024, 128 * 2**20, **kwargs) == (False, 0)
    assert head_slice_plan(128, 24576, 2, 8192, 1024, 128 * 2**20, min_cols=2048, **kwargs) == (
        True,
        8192,
    )


def test_workspace_reuses_capacity_until_a_larger_trie_would_exceed_budget() -> None:
    workspace = ProjectionSliceWorkspace(torch.device("cpu"))
    budget = 16 * ((8 + 4) * 2 + 8)
    large = workspace.acquire_constrained(16, 8, 4, torch.bfloat16, budget)
    small = workspace.acquire_constrained(4, 8, 4, torch.bfloat16, budget)
    assert [t.shape[0] for t in small] == [4, 4, 4]
    assert [t.data_ptr() for t in large] == [t.data_ptr() for t in small]
    assert workspace.workspace_bytes == budget

    expanded = workspace.acquire_constrained(4, 8, 16, torch.bfloat16, budget)
    assert expanded[0].data_ptr() != large[0].data_ptr()
    assert expanded[1].shape == (4, 16)
    assert workspace.workspace_bytes == 4 * ((8 + 16) * 2 + 8) < budget


@pytest.mark.parametrize(  # type: ignore[misc]
    "window, head_dtype, columns",
    [
        ((128, 65536), None, 65536),
        ((128, 65536), torch.float32, 65536),
        ((1, 65536), None, 65664),
        (None, None, 65792),
    ],
)
def test_dynamic_decode_checks_native_projection_before_allocation(
    window: tuple[int, int] | None, head_dtype: torch.dtype | None, columns: int
) -> None:
    from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import (
        GPUBeamStageRunner,
        _hidden_logits,
    )

    weight = torch.empty((65792, 8), dtype=torch.bfloat16)
    hidden = weight.new_empty((128, 8))
    processor = SimpleNamespace(org_vocab_size=65665, head_dtype=head_dtype, _gr_vocab_slice=window)
    model = SimpleNamespace(
        logits_processor=processor, lm_head=SimpleNamespace(weight=weight), compute_logits=Mock()
    )
    pool = SimpleNamespace(constrained_budget=None)
    owner: Any = GPUBeamStageRunner.__new__(GPUBeamStageRunner)
    owner.worker = SimpleNamespace(model=model, _beam_postprocess_workspaces=pool)
    owner.gr_settings = SimpleNamespace(head_slice="auto")
    owner.backend = Mock(spec=CUDAConstraintBackend)
    owner.dynamic = object()
    owner._head_slice_request = 0
    owner._head_layout = None
    owner._head_buffers = Mock()

    required = 128 * columns * (head_dtype or weight.dtype).itemsize
    for budget in (8 << 20, required - 1):
        pool.constrained_budget = budget
        with pytest.raises(ValueError, match=f"at least {required} bytes"):
            _hidden_logits(owner, hidden)
    model.compute_logits.assert_not_called()
    pool.constrained_budget = required
    assert _hidden_logits(owner, hidden) is model.compute_logits.return_value
    model.compute_logits.assert_called_once_with(hidden)


@pytest.mark.parametrize(  # type: ignore[misc]
    "slice_mb, projection_mb, retained_rows",
    [(70, 128, 1024), (128, 70, 1024), (0, 128, 2048), (0, 70, 1024)],
)
def test_trie_switch_limits_retained_rows_by_both_budgets(
    monkeypatch: pytest.MonkeyPatch, slice_mb: int, projection_mb: int, retained_rows: int
) -> None:
    from vllm_gr.v1.worker.cuda import streaming_constrained_head as streaming

    vocab = 65536
    processor = SimpleNamespace(org_vocab_size=vocab, head_dtype=None)
    weight = torch.empty((vocab, 8), dtype=torch.bfloat16)
    monkeypatch.setattr(streaming, "eligible_head", lambda *a, **kw: (weight, processor))
    worker = SimpleNamespace(
        vllm_config=engine_config(head_slice="auto", head_slice_max_mb=slice_mb),
        _beam_postprocess_workspaces=SimpleNamespace(constrained_budget=projection_mb << 20),
    )
    # The second Trie fits at 1024 rows but retaining 2048 now takes over 80 MiB.
    for rows, candidates, capacity in ((2048, 1024, 2048), (1024, 4096, retained_rows)):
        backend = Mock(spec=CUDAConstraintBackend, projected_vocab_window=(0, vocab))
        backend.candidate_capacity.return_value = candidates
        head = StreamingConstrainedHead.for_worker(worker, backend, rows, 128)
        assert head is not None and head.cols == 16384
        head.workspace.acquire_constrained(
            rows, head.cols, head.candidate_columns, head.logits_dtype, head.max_bytes
        )
        assert head.workspace.workspace_bytes == capacity * ((head.cols + candidates) * 2 + 8)


def test_projection_workspace_cleanup_is_independent_of_constraints() -> None:
    from vllm_gr.v1.worker.model_runner_patch import close_constraint_backend

    backend, workspace = Mock(), Mock()
    runner = SimpleNamespace(constraint_backend=backend, _gr_head_slice_workspace=workspace)
    close_constraint_backend(runner)
    backend.close.assert_called_once()
    workspace.release.assert_not_called()
    close_head_slice_workspace(runner)
    close_head_slice_workspace(runner)
    workspace.release.assert_called_once()
    assert not hasattr(runner, "_gr_head_slice_workspace")


def test_prewarm_oom_rejects_publication_and_closes_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.helpers.gr_config import update_worker_config
    from vllm_gr.constraints.versioned_table import INITIAL_CONSTRAINT_VERSION
    from vllm_gr.v1.worker import hot_update
    from vllm_gr.v1.worker.cuda import streaming_constrained_head
    from vllm_gr.v1.worker.cuda.v2.gpu_model_runner_v2_patch import prewarm_replacement

    old, candidate = Mock(vocab_slice=None), Mock(vocab_slice=None)
    old.info.table_metadata.trie_count = candidate.info.table_metadata.trie_count = 2
    worker = SimpleNamespace(device="cuda", vllm_config=engine_config(head_slice=8192))
    update_worker_config(worker, beam_max_width=4)
    prewarm = Mock(side_effect=torch.OutOfMemoryError("prewarm out of memory"))
    monkeypatch.setattr(streaming_constrained_head, "prewarm_streaming_constrained_head", prewarm)
    monkeypatch.setattr(hot_update, "_load_trie", Mock(return_value=candidate))
    manager = hot_update.versioned_constraint_table(worker, old, before_publish=prewarm_replacement)

    with pytest.raises(torch.OutOfMemoryError, match="prewarm out of memory"):
        manager.reload("candidate", "new")
    prewarm.assert_called_once_with(worker, candidate, 4)
    candidate.close.assert_called_once()
    old.close.assert_not_called()
    assert manager.version == INITIAL_CONSTRAINT_VERSION and manager.get() is old


@pytest.mark.parametrize(  # type: ignore[misc]
    "head_dtype,batch_invariant,transformed_logits,eligible,streaming",
    [
        (None, False, False, True, True),
        (torch.bfloat16, False, False, True, True),
        (torch.float16, False, False, False, False),
        (torch.float32, False, False, False, True),
        (None, False, True, False, False),
        (torch.bfloat16, False, True, False, False),
        (torch.float32, False, True, False, False),
        (torch.float32, True, False, False, False),
    ],
)
def test_streaming_uses_shared_native_projection_guard(
    monkeypatch: pytest.MonkeyPatch,
    head_dtype: torch.dtype | None,
    batch_invariant: bool,
    transformed_logits: bool,
    eligible: bool,
    streaming: bool,
) -> None:
    from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM

    class TransformedLogits(Qwen3ForCausalLM):  # type: ignore[misc]
        def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
            return super().compute_logits(torch.nn.functional.normalize(hidden_states, dim=-1))

    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", batch_invariant)
    vocab = 24576
    with FakeTensorMode():
        backend = Mock(spec=CUDAConstraintBackend, projected_vocab_window=(0, vocab))
        backend.candidate_capacity.return_value = 4
        processor = LogitsProcessor.__new__(LogitsProcessor)
        torch.nn.Module.__init__(processor)
        processor.org_vocab_size = vocab
        processor.head_dtype = head_dtype
        processor.logits_as_input = False
        processor.soft_cap = None
        processor.scale = 1.0
        model_class = TransformedLogits if transformed_logits else Qwen3ForCausalLM
        model = model_class.__new__(model_class)
        torch.nn.Module.__init__(model)
        model.lm_head = plain_head(torch.empty((vocab, 32), device="cuda", dtype=torch.bfloat16))
        model.logits_processor = processor
        worker = SimpleNamespace(
            vllm_config=engine_config(head_slice=16384),
            parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
            model_config=SimpleNamespace(),
            model=model,
        )
        assert (eligible_head(worker) is not None) == eligible
        head = StreamingConstrainedHead.for_worker(worker, backend, 4, 4)
        assert (head is not None) == streaming
        if head is not None:
            assert head.logits_dtype == (head_dtype or torch.bfloat16)


def test_automatic_window_budget_preserves_reference_projection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.v1.worker.cuda import streaming_constrained_head as streaming

    vocab = 24576
    backend = Mock(spec=CUDAConstraintBackend, projected_vocab_window=(0, vocab))
    backend.candidate_capacity.return_value = 4
    processor = SimpleNamespace(org_vocab_size=vocab, head_dtype=None)
    weight = torch.empty((vocab, 8), dtype=torch.bfloat16)
    monkeypatch.setattr(streaming, "eligible_head", lambda *a, **kw: (weight, processor))
    monkeypatch.setattr(streaming, "get_vocab_slice", lambda processor: None)
    pool = SimpleNamespace(constrained_budget=None)
    worker = SimpleNamespace(
        vllm_config=engine_config(head_slice="auto"), _beam_postprocess_workspaces=pool
    )
    for rows, cols in ((4, 0), (1024, 16384)):
        minimum = rows * (cols * 2 + 16 if cols else vocab * 2)
        for budget in (minimum, 2**30):
            pool.constrained_budget = budget
            head = StreamingConstrainedHead.for_worker(worker, backend, rows, 4)
            assert (head.cols if head else 0) == cols
        pool.constrained_budget = minimum - 1
        with pytest.raises(ValueError, match=f"at least {minimum} bytes"):
            StreamingConstrainedHead.for_worker(worker, backend, rows, 4)


def test_direct_projection_requires_native_qwen3_method() -> None:
    from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
    from vllm.model_executor.models.qwen3_moe import Qwen3MoeForCausalLM

    from vllm_gr.models import ProjectionCapabilities, projection_capabilities

    class Inherited(Qwen3ForCausalLM):  # type: ignore[misc]
        pass

    class OtherModel:
        def compute_logits(self, hidden: torch.Tensor) -> torch.Tensor:
            return hidden

    dense = Inherited.__new__(Inherited)
    moe = Qwen3MoeForCausalLM.__new__(Qwen3MoeForCausalLM)

    class Override(Inherited):
        def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return hidden_states

    assert projection_capabilities(dense) == ProjectionCapabilities(
        direct_head=True, indexed_stage=True, piecewise_capture=True
    )
    assert projection_capabilities(moe) == ProjectionCapabilities(indexed_stage=True)
    for model in (
        Override.__new__(Override),
        OtherModel(),
        SimpleNamespace(),
        SimpleNamespace(compute_logits=lambda hidden: hidden),
    ):
        assert projection_capabilities(model) == ProjectionCapabilities()


def test_configuration_does_not_authorize_projection() -> None:
    from vllm_gr.models import (
        model_features,
        projection_capabilities,
        supports_transposed_head,
    )

    dense = model_features("qwen3")
    moe = model_features("qwen3_moe")
    assert dense.preserve_bf16_rounding and not moe.preserve_bf16_rounding
    assert moe.unquantized_moe and not dense.unquantized_moe
    assert dense.fused_qkv and moe.fused_qkv
    assert not any(model_features("unknown"))
    config = SimpleNamespace(architectures=["Qwen3ForCausalLM"])
    assert supports_transposed_head(config)
    assert not supports_transposed_head(SimpleNamespace(architectures=["Qwen3MoeForCausalLM"]))
    assert not projection_capabilities(SimpleNamespace(config=config)).direct_head
