# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Stage execution on the Cambricon ModelRunner V2."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from vllm.config import CUDAGraphMode
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.v1.outputs import ModelRunnerOutput
from vllm_mlu.model_executor.models.sp_utils import set_sp_forward_context
from vllm_mlu.v1.worker.gpu.model_runner import MLUModelRunner

from vllm_gr.config import GRConfig
from vllm_gr.constraints.versioned_table import current_backend
from vllm_gr.platforms import fence_attention_selection_cache
from vllm_gr.v1.attention.backends.beam_attn_mlu import MLUPagedBeamKVPool
from vllm_gr.v1.beam.batch_contracts import BeamBatchOutput, BeamBatchResult, BeamRequestOutput
from vllm_gr.v1.beam.dispatch import (
    GR_RETIRE_OUTPUT_ATTR,
    GR_RETIRE_RESULT_ATTR,
    GR_WORKER_RESULT_ATTR,
    GRDispatchSession,
    GRRetireMetadata,
    GRRetireResult,
    GRStageKind,
    GRStageMetadata,
    GRWorkerResult,
    validate_dispatch,
    validate_dispatch_session,
)
from vllm_gr.v1.worker.gr_execution import (
    _NOT_A_STAGE_FRAME,
    _dispatch_retirement_frame,
    _dispatch_stage_frame,
)
from vllm_gr.v1.worker.model_runner_patch import (
    close_constraint_backend,
    make_load_model_with_constraint_backend,
)
from vllm_gr.v1.worker.runner import sample_gr_tokens

from .beam_state import MLUBeamState
from .decode_graph import MLUBeamDecodeGraph
from .prefill_graph import MLUBeamPrefillGraph

if TYPE_CHECKING:
    from torch import nn

    from vllm_gr.v1.attention.backends.beam_attn_mlu import MLUBeamKVPool


@dataclass(slots=True)
class _BeamOwner:
    dispatch: GRDispatchSession
    last_stage: GRStageMetadata
    state: MLUBeamState
    prompt_blocks: torch.Tensor
    protocol_version: int
    logits: torch.Tensor | None = None
    terminal: bool = False


class MLUGRModelRunner(MLUModelRunner):
    """Keep native Prefill and execute the two GR Decode forwards."""

    _gr_ready = False
    _gr_pending_stage_sample = False
    _gr_attention_execution: MLUBeamKVPool | MLUPagedBeamKVPool | None = None
    _gr_decode_graph: MLUBeamDecodeGraph | None = None
    _gr_prefill_graph: MLUBeamPrefillGraph | None = None
    _gr_owner: _BeamOwner | None = None
    _last_gr_retirement: GRRetireMetadata | None = None
    _load_with_constraints = make_load_model_with_constraint_backend(
        MLUModelRunner.load_model,
        prepare_backend=lambda runner, backend: runner._warmup_beam_selection(backend),
    )
    sample_tokens = sample_gr_tokens(MLUModelRunner.sample_tokens)

    def load_model(
        self,
        load_dummy_weights: bool = False,
        *args,
        model: nn.Module | None = None,
        **kwargs,
    ) -> None:
        gr = GRConfig.from_vllm_config(self.vllm_config)
        try:
            if gr.beam_max_width is None:
                super().load_model(load_dummy_weights, *args, model=model, **kwargs)
            else:
                self._load_with_constraints(load_dummy_weights, *args, model=model, **kwargs)
                self._gr_loaded_config = gr
        finally:
            fence_attention_selection_cache()

    @torch.inference_mode()
    def _warmup_beam_selection(self, backend) -> None:
        width = backend.info.max_top_k
        state = MLUBeamState(device=self.device, beam_width=width, temperature=0)
        logits = torch.zeros((width, self.vocab_size), device=self.device, dtype=self.dtype)
        for step in range(3):
            failure = state.advance(logits[: 1 if step == 0 else width], backend, item_index=0)
            if failure is not None:
                raise RuntimeError(f"MLU Beam constraint warmup failed: {failure.message}")

    def initialize_kv_cache(self, *args, **kwargs) -> None:
        super().initialize_kv_cache(*args, **kwargs)
        gr = GRConfig.from_vllm_config(self.vllm_config)
        if gr.beam_max_width is None:
            return
        from vllm.model_executor.layers.attention.attention import Attention

        from vllm_gr.v1.attention.backends.beam_attn_mlu import MLUBeamKVPool

        layers = {
            name: layer
            for name, layer in self.compilation_config.static_forward_context.items()
            if isinstance(layer, Attention)
        }
        if len(self.kv_cache_config.kv_cache_groups) != 1:
            raise RuntimeError("MLU Beam requires one uniform native KV cache group")
        block_size = self.kv_cache_config.kv_cache_groups[0].kv_cache_spec.block_size
        if tuple(self.kernel_block_sizes) != (block_size,):
            raise RuntimeError("MLU Beam requires one native kernel block per scheduler block")
        if gr.deployment.mlu_paged_decode:
            self._gr_attention_execution = MLUPagedBeamKVPool(
                layers, width=gr.beam_max_width, max_prompt_length=self.model_config.max_model_len
            )
        else:
            self._gr_attention_execution = MLUBeamKVPool(layers, width=gr.beam_max_width)
        if gr.beam_graph_enabled:
            self._gr_decode_graph = MLUBeamDecodeGraph(self.device, self._decode_hidden)
        if gr.deployment.prefill_graph_enabled:
            self._gr_prefill_graph = MLUBeamPrefillGraph(self.device)
        self._gr_ready = True

    def execute_model(self, scheduler_output, *args, **kwargs):
        retire = _dispatch_retirement_frame(self, scheduler_output)
        if retire is not None:
            return retire
        result = _dispatch_stage_frame(
            self, scheduler_output, MLUModelRunner.execute_model, *args, **kwargs
        )
        if result is not _NOT_A_STAGE_FRAME:
            return result
        return super().execute_model(scheduler_output, *args, **kwargs)

    @torch.inference_mode()
    def execute_gr_stage(self, scheduled, original, *args, **kwargs) -> None:
        owner = self._gr_owner
        if owner is None:
            dispatch = validate_dispatch_session(scheduled)
            (stage,) = validate_dispatch(scheduled, session=dispatch)
            request = stage.session_init
            if request is None or len(request.items) != 1:
                raise ValueError("MLU Beam Prefill requires one initialized item")
            owner = _BeamOwner(
                dispatch,
                stage,
                MLUBeamState(
                    device=self.device,
                    beam_width=stage.beam_params.beam_width,
                    temperature=stage.beam_params.temperature,
                ),
                self._prompt_block_ids(stage),
                request.protocol_version,
            )
            self._gr_owner = owner
            owner.logits = self._prefill_logits(scheduled, original, *args, **kwargs)
            return
        (stage,) = validate_dispatch(scheduled, previous=owner.last_stage, session=owner.dispatch)
        owner.last_stage = stage
        if not owner.terminal:
            owner.logits = self._decode_logits(owner)

    def _prompt_block_ids(self, stage: GRStageMetadata) -> torch.Tensor:
        block_size = self.kv_cache_config.kv_cache_groups[0].kv_cache_spec.block_size
        pages = (stage.num_prompt_tokens + block_size - 1) // block_size
        if stage.kv_blocks is None or len(stage.kv_blocks) != 1 or len(stage.kv_blocks[0]) < pages:
            raise ValueError("MLU Beam dispatch does not identify all native prompt KV pages")
        return torch.tensor(stage.kv_blocks[0][:pages], dtype=torch.int32, device=self.device)

    def _prefill_logits(self, scheduled, original, *args, **kwargs) -> torch.Tensor:
        # vLLM 0.33 stages native prefill tokens with a list truth test.
        # The GR dispatcher has already detached these request records.
        for request in scheduled.scheduled_new_reqs:
            if isinstance(request.prefill_token_ids, np.ndarray):
                request.prefill_token_ids = request.prefill_token_ids.tolist()
        graph = self._gr_prefill_graph
        with graph.wrap(self.model) if graph is not None else nullcontext():
            result = original(self, scheduled, *args, **kwargs)
        native = self.execute_model_state
        self.execute_model_state = None
        if result is not None or native is None or native.hidden_states is None:
            raise RuntimeError("MLU native Prefill must return one pending hidden-state batch")
        batch = native.input_batch
        if tuple(batch.req_ids) != self._gr_owner.last_stage.request_ids or (
            batch.logits_indices.numel() != 1
        ):
            raise ValueError("MLU Beam Prefill must project one final query row")
        self.postprocess_num_computed_tokens(batch)
        return self.model.compute_logits(native.hidden_states[batch.logits_indices]).contiguous()

    def _decode_logits(self, owner: _BeamOwner) -> torch.Tensor:
        stage, state = owner.last_stage, owner.state
        if stage.kind is not GRStageKind.DECODE or stage.decode_step is None:
            raise RuntimeError("MLU GR Decode requires initialized attention and a Decode frame")
        pool = self._gr_attention_execution
        if stage.decode_step == 0 and isinstance(pool, MLUPagedBeamKVPool):
            # Pack the current owner's prompt before graph capture or replay.
            pool.prepare_prompt(owner.prompt_blocks, stage.num_prompt_tokens)
        positions = torch.full(
            (state.beam_width,),
            stage.num_prompt_tokens + stage.decode_step,
            dtype=torch.int32,
            device=self.device,
        )
        forward = (
            self._decode_hidden if self._gr_decode_graph is None else self._gr_decode_graph.run
        )
        hidden = forward(
            state.input_ids,
            positions,
            owner.prompt_blocks,
            stage.num_prompt_tokens,
            state.active_mask,
            stage.decode_step + 1,
        )
        return self.model.compute_logits(hidden).contiguous()

    def _decode_hidden(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        prompt_blocks: torch.Tensor,
        prompt_length: int,
        active_rows: torch.Tensor,
        suffix_length: int,
    ) -> torch.Tensor:
        pool = self._gr_attention_execution
        if pool is None:
            raise RuntimeError("MLU GR Decode requires initialized attention")
        width = input_ids.numel()
        with (
            pool.decode(prompt_blocks, prompt_length, active_rows, suffix_length),
            set_forward_context(
                None,
                self.vllm_config,
                num_tokens=width,
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
                batch_descriptor=BatchDescriptor(num_tokens=width, uniform=True),
                slot_mapping={},
            ),
            set_sp_forward_context(None, self.vllm_config, width, clear_sp_context=True),
        ):
            return self.model(input_ids=input_ids, positions=positions)

    @torch.inference_mode()
    def sample_gr_stage(self, grammar_output=None) -> ModelRunnerOutput:
        owner = self._gr_owner
        if owner is None or grammar_output is not None:
            raise RuntimeError("MLU Beam sampling requires a pending stage and no native grammar")
        stage = owner.last_stage
        (request_id,) = stage.request_ids
        terminal_result = None
        produced = 0
        if not owner.terminal:
            logits, owner.logits = owner.logits, None
            if logits is None:
                raise RuntimeError("MLU Beam sampling has no pending logits")
            failure = owner.state.advance(
                logits, current_backend(self.constraint_backend), item_index=0
            )
            owner.terminal = failure is not None or stage.is_last_stage
            if failure is not None:
                terminal_result = BeamBatchResult(
                    owner.protocol_version, stage.session_id, None, failure
                )
            else:
                produced = 1
                if stage.is_last_stage:
                    sequences = owner.state.final_sequences(stage.output_options)
                    output = BeamBatchOutput((BeamRequestOutput(0, request_id, sequences),))
                    terminal_result = BeamBatchResult(
                        owner.protocol_version, stage.session_id, output, None
                    )
                elif stage.kind is GRStageKind.DECODE:
                    self._gr_attention_execution.reorder(
                        owner.state.parent_ids, owner.state.active_mask
                    )
        out = ModelRunnerOutput([request_id], {request_id: 0}, [[0] if produced else []])
        receipt = GRWorkerResult(
            stage.session_id,
            stage.dispatch_id,
            stage.stage_index,
            produced,
            stage.output_device_state,
            owner.terminal,
            terminal_result,
            owner_generation=stage.owner_generation,
        )
        setattr(out, GR_WORKER_RESULT_ATTR, {stage.session_id: receipt})
        return out

    def retire_gr_stage(self, scheduled) -> ModelRunnerOutput:
        retirement = getattr(scheduled, GR_RETIRE_OUTPUT_ATTR)
        owner = self._gr_owner
        if (
            not isinstance(retirement, GRRetireMetadata)
            or scheduled.total_num_scheduled_tokens
            or scheduled.num_scheduled_tokens
            or retirement.session_id not in scheduled.finished_req_ids
            or self._gr_pending_stage_sample is not False
        ):
            raise ValueError("Invalid MLU Beam retirement")
        if owner is None:
            if self._last_gr_retirement != retirement:
                raise ValueError("MLU Beam retirement has no matching owner")
        elif (
            retirement.session_id != owner.last_stage.session_id
            or retirement.owner_generation != owner.last_stage.owner_generation
            or (
                self._last_gr_retirement is not None
                and retirement.retire_id <= self._last_gr_retirement.retire_id
            )
        ):
            raise ValueError("Stale MLU Beam retirement identity")
        else:
            self.finish_requests(scheduled)
            self.free_states(scheduled)
            self._gr_attention_execution.reset()
            torch.mlu.current_stream(self.device).synchronize()
            self._gr_owner = None
            self._last_gr_retirement = retirement
        output = ModelRunnerOutput([], {})
        setattr(
            output,
            GR_RETIRE_RESULT_ATTR,
            GRRetireResult(
                retirement.session_id, retirement.owner_generation, retirement.retire_id, True
            ),
        )
        return output

    def gr_graph_status(self) -> dict:
        decode = self._gr_decode_graph
        status = decode.status() if decode is not None else {"captured": {}, "fallback": {}}
        if self._gr_prefill_graph is not None:
            status["prefill"] = self._gr_prefill_graph.status()
        return status

    def shutdown(self) -> None:
        self._gr_ready = False
        self._gr_owner = None
        prefill, self._gr_prefill_graph = self._gr_prefill_graph, None
        decode, self._gr_decode_graph = self._gr_decode_graph, None
        try:
            if prefill is not None:
                prefill.close()
        finally:
            try:
                if decode is not None:
                    decode.close()
            finally:
                self._gr_attention_execution = None
                try:
                    close_constraint_backend(self)
                finally:
                    super().shutdown()
