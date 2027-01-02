# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Reusable CUDA stage builders; allocations and ownership stay local to each call."""

from __future__ import annotations

import gc
import math
from collections.abc import Callable
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import msgspec
import numpy as np
import torch

from tests.constraints.test_multi_catalog import SIDS, make_tries
from tests.constraints.test_table import make_table
from tests.helpers.beam_requests import make_batch_request, make_multi_batch_request
from tests.helpers.gr_config import (
    engine_config,
    table_constraint,
    update_worker_config,
    worker_config,
)
from vllm_gr.config import SUPPORTED_BEAM_BATCH_SIZES, GRConfig
from vllm_gr.config.models import DEFAULT_DEPLOYMENT
from vllm_gr.constraints.loader import _upload_cuda_backend
from vllm_gr.constraints.versioned_table import VersionedConstraintTable
from vllm_gr.v1.attention.backends.beam_attn import BeamAttentionImpl
from vllm_gr.v1.attention.backends.cuda.context import (
    CudaBeamAttentionContext as BeamAttentionContext,
)
from vllm_gr.v1.beam.dispatch import (
    GR_STAGE_OUTPUT_ATTR,
    GRDeviceStateRef,
    GRStageKind,
    GRStageMetadata,
)
from vllm_gr.v1.beam.execution_batch import BeamBatchExecutionView
from vllm_gr.v1.beam.session import BeamSearchSession
from vllm_gr.v1.worker.cuda.beam_search_runner import (
    BeamBatchSearchRunner,
    BeamSearchRunner,
)
from vllm_gr.v1.worker.cuda.beam_state import BeamSearchState
from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import (
    BeamRequestBinding,
    GPUBeamStageRunner,
)
from vllm_gr.v1.worker.cuda.gpu_postprocess_workspace import BeamPostprocessWorkspace
from vllm_gr.v1.worker.cuda.gr_inputs import GRInputBuffers
from vllm_gr.v1.worker.cuda.v2.gpu_beam_stage_runner_v2 import CudaStageHooksV2

# mypy: disable-error-code="no-untyped-def,no-untyped-call"


def metadata(
    stage: int = 0,
    dispatch: int | None = None,
    output: bool = True,
    n: int = 3,
    candidate_width: int | None = None,
) -> GRStageMetadata:
    request = make_batch_request(n)
    return GRStageMetadata(
        session_id=request.batch_id,
        dispatch_id=stage if dispatch is None else dispatch,
        stage_index=stage,
        kind=GRStageKind.PREFILL if stage == 0 else GRStageKind.DECODE,
        decode_step=stage - 1 if stage else None,
        is_last_stage=output and stage == n - 1,
        input_device_state=GRDeviceStateRef(request.batch_id, stage - 1) if stage else None,
        output_device_state=GRDeviceStateRef(request.batch_id, stage),
        beam_params=msgspec.structs.replace(
            request.beam_params, stop_token_ids=(), candidate_width=candidate_width
        ),
        output_options=request.output_options,
        num_prompt_tokens=7,
        produces_output=output,
        request_ids=(request.batch_id,),
        num_prompt_tokens_by_request=(7,),
    )


def dispatch(m: GRStageMetadata) -> SimpleNamespace:
    result = SimpleNamespace(
        num_scheduled_tokens={m.session_id: 7 if m.stage_index == 0 else 1},
        scheduled_new_reqs=(),
    )
    setattr(result, GR_STAGE_OUTPUT_ATTR, {m.session_id: m})
    return result


def v2_prefill_state(scheduled: SimpleNamespace, hidden_states: torch.Tensor) -> SimpleNamespace:
    """Native V2 ``execute_model_state`` published by a GR Prefill forward.

    ``CudaStageHooksV2.prefill_logits`` derives logits from ``hidden_states``
    through ``input_batch`` (one logit row per request, in GR request order);
    pre-computed logits are never read.
    """
    stage = next(iter(getattr(scheduled, GR_STAGE_OUTPUT_ATTR).values()))
    rows = len(stage.request_ids)
    assert hidden_states.shape[0] == rows
    return SimpleNamespace(
        hidden_states=hidden_states,
        input_batch=SimpleNamespace(
            req_ids=list(stage.request_ids),
            cu_num_logits_np=list(range(rows + 1)),
            logits_indices=torch.arange(rows, device=hidden_states.device),
        ),
    )


def runtime(
    dtype=torch.float16,
    n=3,
    stop_token_ids=(),
    candidate_width=None,
    *,
    unconstrained=False,
    gr_options=None,
    hooks_cls=CudaStageHooksV2,
):
    context = BeamAttentionContext(3, 4, 1, 5, 8, 2, torch.device("cuda"), dtype)
    top_k = 4 if candidate_width is None else candidate_width
    state = BeamSearchState(
        context.decision,
        beam_width=4,
        max_new_tokens=n,
        stop_token_ids=stop_token_ids,
        ignore_stop_tokens=True,
        candidate_width=top_k,
    )
    # A one-request batch owns request-major state, workspace, and KV row 0.
    slot = context.registry.allocate("session-0", 4, 7)
    session = BeamSearchSession("session-0", slot, context)
    session.begin_session(4, 7, decision_index=0)
    workspace = BeamPostprocessWorkspace.allocate(
        max_batch=3,
        beam_width=4,
        top_k=top_k,
        max_decode_steps=5,
        device="cuda",
        logits_dtype=dtype,
    )
    runner = BeamSearchRunner(session, state, workspace)
    beam = BeamBatchSearchRunner(
        (runner,),
        BeamBatchExecutionView.from_stage_metadata(metadata(n, candidate_width=candidate_width)),
    )
    backend, _ = _upload_cuda_backend(
        make_table(), device=torch.device("cuda"), max_top_k=max(4, top_k), max_rows=4
    )
    backend.mark_ready()
    worker = SimpleNamespace(
        vllm_config=engine_config(**(gr_options or {})),
        _beam_sessions={"session-0": session},
        model_config=SimpleNamespace(max_model_len=64),
        kv_cache_config=SimpleNamespace(kv_cache_groups=[SimpleNamespace(block_size=16)]),
        execute_model_state=None,
        postprocess_num_computed_tokens=Mock(),
        finish_requests=Mock(),
        free_states=Mock(),
        add_requests=Mock(),
        update_requests=Mock(),
        block_tables=SimpleNamespace(apply_staged_writes=Mock()),
        _update_states=Mock(),
    )
    owner = GPUBeamStageRunner(
        worker,
        beam,
        (BeamRequestBinding("session-0", 0, "session-0", 0, 0, 0),),
        None if unconstrained else backend,
        hooks=hooks_cls(worker),
    )
    owner.metadata = SimpleNamespace(
        suffix_cu_seqlens_q_device=torch.arange(5, device="cuda", dtype=torch.int32),
        suffix_seqlens_kv_device=torch.empty(4, device="cuda", dtype=torch.int32),
        suffix_cu_seqlens_k_device=torch.empty(5, device="cuda", dtype=torch.int32),
    )
    owner.temperatures.fill_(1)
    owner.prefixes.fill_(-1)
    return owner


def prepare_binding(owner, entry):
    """Prime the CPU/upload contract for tests that isolate device binding."""
    if owner.inputs is None:
        owner.inputs = GRInputBuffers(owner.beam.state.beam_width, 64, 16, owner.beam.state.device)
    slot = owner.pending[1] if owner.pending is not None else 0
    owner.prepared = owner.inputs.prepare_cpu(
        entry.metadata, entry.binding, block_ids=[[1]], slot=slot
    )
    owner.device_positions = owner.inputs.upload(owner.prepared)["positions"]
    owner.prepare_decode(entry)


def admission_worker(
    sliding_windows: tuple[int | None, ...] = (None, None),
    dtype: torch.dtype = torch.float16,
    *,
    max_rows: int = 4,
    beam_width: int = 4,
    top_k: int = 4,
    table: Any = None,
) -> SimpleNamespace:
    device = torch.device("cuda", torch.accelerator.current_device_index())
    table = make_table() if table is None else table
    backend, _ = _upload_cuda_backend(table, device=device, max_top_k=top_k, max_rows=max_rows)
    backend.mark_ready()
    workspace = BeamPostprocessWorkspace.allocate(
        max_batch=max(SUPPORTED_BEAM_BATCH_SIZES),
        beam_width=beam_width,
        top_k=top_k,
        max_decode_steps=3,
        device=device,
        logits_dtype=dtype,
    )
    layers = {
        f"layer.{i}": SimpleNamespace(
            impl=BeamAttentionImpl(
                num_heads=1,
                head_size=32,
                scale=32**-0.5,
                num_kv_heads=1,
                alibi_slopes=None,
                sliding_window=window,
                kv_cache_dtype="auto",
            )
        )
        for i, window in enumerate(sliding_windows)
    }
    return SimpleNamespace(
        device=device,
        use_async_scheduling=True,
        speculative_config=None,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1
        ),
        model_config=SimpleNamespace(
            dtype=dtype,
            max_model_len=64,
            is_encoder_decoder=False,
            is_hybrid=False,
            hf_config=SimpleNamespace(architectures=[]),
            get_vocab_size=lambda: backend.info.table_metadata.vocab_size,
            get_head_size=lambda: 32,
            get_num_kv_heads=lambda _: 1,
            get_num_attention_heads=lambda _: 1,
            get_num_layers=lambda _: len(layers),
        ),
        supports_mm_inputs=False,
        cache_config=SimpleNamespace(cache_dtype="auto", sliding_window=None),
        vllm_config=worker_config(
            GRConfig(
                deployment=DEFAULT_DEPLOYMENT,
                beam_max_width=beam_width,
                beam_max_decode_steps=3,
                enable_short_suffix_attention=False,
                beam_candidate_width=None if top_k == beam_width else top_k,
                constraint=table_constraint(),
            ),
            SimpleNamespace(
                scheduler_config=SimpleNamespace(async_scheduling=True),
            ),
        ),
        constraint_backend=VersionedConstraintTable(backend, loader=lambda _: backend),
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(layer_names=list(layers), block_size=16)]
        ),
        compilation_config=SimpleNamespace(static_forward_context=layers),
        _beam_postprocess_workspaces=SimpleNamespace(
            keys=(workspace.key,), require=Mock(return_value=workspace)
        ),
        postprocess_num_computed_tokens=Mock(),
        finish_requests=Mock(),
        free_states=Mock(),
        add_requests=Mock(),
        update_requests=Mock(),
        block_tables=SimpleNamespace(apply_staged_writes=Mock()),
        _update_states=Mock(),
    )


def install_decode_model(
    worker: SimpleNamespace, forward: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
) -> None:
    """Use a tiny real model with the production graph wrapper and context."""
    from vllm.config import CompilationConfig, ParallelConfig

    class Model(torch.nn.Module):  # type: ignore[misc]
        def forward(self, input_ids, positions):
            return forward(input_ids, positions)

        def compute_logits(self, hidden):
            return hidden

    worker.model = Model()
    worker.vllm_config.compilation_config = CompilationConfig(mode=0)
    worker.vllm_config.parallel_config = ParallelConfig()
    worker.vllm_config.use_cumem_cudagraph_pool = False
    worker._model_forward = lambda **kw: worker.model(
        input_ids=kw["input_ids"], positions=kw["positions"]
    )


def root_dispatch(stage, roots, widths=None, factors=None, *, excludes=None, returns=2, **beam):
    """One stage of a two-prompt session; ``beam`` overrides further Beam parameters."""
    m = metadata(stage)
    request = make_multi_batch_request()
    params = msgspec.structs.replace(
        m.beam_params, dynamic_beam_widths=widths, per_parent_beam_widths=factors, **beam
    )
    options = msgspec.structs.replace(m.output_options, num_return_sequences=returns)
    lists = excludes or (None,) * len(roots)
    items = tuple(
        msgspec.structs.replace(
            item, trie_id=root, excluded_sids=None if sids is None else np.array(sids, np.int32)
        )
        for item, root, sids in zip(request.items, roots, lists)
    )
    request = msgspec.structs.replace(
        request, beam_params=params, output_options=options, items=items
    )
    lengths = tuple(len(item.request.prompt_token_ids) for item in request.items)
    m = replace(
        m,
        beam_params=params,
        output_options=options,
        kv_blocks=((1,), (2,)),
        request_ids=tuple(item.request.request_id for item in request.items),
        num_prompt_tokens=sum(lengths),
        num_prompt_tokens_by_request=lengths,
        session_init=request if stage == 0 else None,
    )
    scheduled = dispatch(m)
    scheduled.num_scheduled_tokens = {
        req: lengths[i] if stage == 0 else 1 for i, req in enumerate(m.request_ids)
    }
    return scheduled


def catalog_worker(base, *, graph=False, capture=False, table=None, beam_width=4, top_k=4):
    """A two-prompt Beam worker over ``table`` (both toy catalogs) whose model emits ``base``."""
    from vllm_gr.v1.worker.cuda.v2.gpu_model_runner_v2_resources import (
        capture_multibatch_forward,
    )

    # Retire cyclic graph owners before a new capture can allocate and trigger GC.
    # Destroying a previous CUDAGraph during capture invalidates the active stream.
    gc.collect()
    worker = admission_worker(
        max_rows=2 * beam_width,
        beam_width=beam_width,
        top_k=top_k,
        table=make_tries() if table is None else table,
    )
    worker.model_config.enforce_eager = not graph
    update_worker_config(worker, beam_graph_enabled=graph)
    base = base.to(worker.device)
    install_decode_model(worker, lambda ids, positions: base.expand(ids.numel(), -1).contiguous())
    if capture:
        # V2 publishes fixed-width Decode graphs only through startup capture,
        # which must fit the backend capacity: B * W <= max_rows.
        deployment = GRConfig.from_vllm_config(worker.vllm_config).deployment
        update_worker_config(worker, deployment=replace(deployment, beam_batch_sizes=(2,)))
        update_worker_config(worker, beam_worker_decision=True)
        assert capture_multibatch_forward(worker, allow_eager_fallback=False)
    return worker


def expected_beams(
    roots,
    base,
    widths=None,
    factors=None,
    *,
    excludes=None,
    catalogs=SIDS,
    width=4,
    offset=0,
    gaps=None,
):
    """Beam over each prompt's catalog from full-window log-probabilities of ``base``.

    A prompt's banned SIDs never enter step 2, and nothing pads a short result. A 2-D
    ``base`` holds one logits row per parent's last token, its last row the Prefill's. With
    ``catalogs=None`` (unconstrained mode), each parent offers its stage width of finite
    tokens. ``gaps``, if given, collects the score gap at every Top-K and Beam cutoff.
    """
    rows = base.float()
    scores = torch.where(rows.isfinite(), rows, float("-inf")).log_softmax(-1).cpu().tolist()
    expected = []
    for root, banned in zip(roots, excludes or (None,) * len(roots)):
        beams: list[tuple[tuple[int, ...], float]] = [((), 0.0)]
        for stage in range(3):
            kept = width if widths is None else widths[stage]
            cap = factors[stage] if factors else kept if catalogs is None else None
            choices = []
            for prefix, score in beams:
                row = scores[prefix[-1] if prefix else -1] if base.dim() == 2 else scores
                if catalogs is None:
                    children = {token for token, value in enumerate(row) if value > -math.inf}
                else:
                    children = {sid[stage] for sid in catalogs[root] if sid[:stage] == prefix}
                if stage == 2:
                    children -= {c for a, b, c in banned or () if (a, b) == prefix}
                ranked = sorted(children, key=lambda token: row[token - offset], reverse=True)
                _record_gap(gaps, [row[token - offset] for token in ranked], cap)
                for token in ranked[:cap]:
                    total = torch.tensor(score, dtype=torch.float32) + row[token - offset]
                    choices.append((prefix + (token,), float(total)))
            choices.sort(key=lambda entry: -entry[1])
            _record_gap(gaps, [total for _, total in choices], kept)
            beams = choices[:kept]
        expected.append(beams)
    return expected


def _record_gap(gaps, descending, cut):
    if gaps is not None and cut is not None and len(descending) > cut:
        gaps.append(descending[cut - 1] - descending[cut])


def prefill_with(base):
    """The native Prefill forward of a model that emits ``base`` for both prompts."""

    def prefill(worker, scheduled):
        worker.execute_model_state = v2_prefill_state(scheduled, base.repeat(2, 1))

    return prefill
