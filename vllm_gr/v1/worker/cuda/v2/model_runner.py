# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""GR ModelRunner V2, reusing vLLM request state and native graph execution."""

from functools import partialmethod
from typing import Any

import numpy as np
import torch
from vllm import envs
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from vllm_gr.ops.cuda.gr_prefill_ops import prepare_gr_prefill_inputs_cuda
from vllm_gr.v1.beam.batch_contracts import SUPPORTED_BEAM_BATCH_SIZES
from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import (
    _stage_graph_status,
    cancel_finished_stage,
    cuda_graph_runtime_stats,
    execute_cuda_stage,
    execute_gr_retirement,
)
from vllm_gr.v1.worker.cuda.gpu_postprocess_workspace import (
    make_load_model_with_beam_postprocess_workspace,
)
from vllm_gr.v1.worker.cuda.v2 import gpu_model_runner_v2_patch as gr
from vllm_gr.v1.worker.cuda.v2 import gpu_model_runner_v2_resources as resources
from vllm_gr.v1.worker.cuda.v2.gpu_beam_stage_runner_v2 import CudaStageHooksV2
from vllm_gr.v1.worker.cuda.v2.gr_prefill_inputs import GRPrefillInputBuffers
from vllm_gr.v1.worker.model_runner_patch import (
    make_load_model_with_constraint_backend,
    make_shutdown_with_constraint_backend,
)
from vllm_gr.v1.worker.runner import load_gr_model, sample_gr_tokens


class CudaGRModelRunnerV2(GPUModelRunner):
    execute_model = gr.make_patched_execute_model_v2(GPUModelRunner.execute_model)
    sample_tokens = sample_gr_tokens(gr.make_patched_sample_tokens_v2(GPUModelRunner.sample_tokens))
    capture_model = gr.make_patched_capture_model_v2(GPUModelRunner.capture_model)
    initialize_kv_cache = gr.make_patched_initialize_kv_cache_v2(GPUModelRunner.initialize_kv_cache)
    profile_cudagraph_memory = gr.make_patched_profile_cudagraph_memory_v2(
        GPUModelRunner.profile_cudagraph_memory
    )
    load_model = load_gr_model(
        make_load_model_with_constraint_backend(
            make_load_model_with_beam_postprocess_workspace(GPUModelRunner.load_model),
            max_batch=max(SUPPORTED_BEAM_BATCH_SIZES),
            prepare_backend=gr._warmup_constraint_backend,
            before_publish=gr.prewarm_replacement,
        ),
        close_runtime=resources.close_v2_model_runtime,
    )
    shutdown = make_shutdown_with_constraint_backend(
        GPUModelRunner.shutdown, close_runtime=resources.close_v2_model_runtime
    )
    execute_gr_stage = partialmethod(execute_cuda_stage, hooks_type=CudaStageHooksV2)
    retire_gr_stage = execute_gr_retirement
    cancel_finished_gr = cancel_finished_stage
    gr_graph_status = _stage_graph_status
    gr_graph_runtime_stats = cuda_graph_runtime_stats

    def reload_weights(self, *args, **kwargs):
        # A backbone-only update can change the distribution even when the
        # head loader never runs. Never write new samples under the old key.
        from vllm_gr.v1.worker.lm_head_cache import invalidate_slice_orders

        invalidate_slice_orders(getattr(self.get_model(), "lm_head", None))
        super().reload_weights(*args, **kwargs)

    def on_target_weights_replaced(self) -> None:
        # Native weight transfer bypasses reload_weights but shares this hook.
        super().on_target_weights_replaced()
        if getattr(self, "_beam_postprocess_workspaces", None) is not None:
            from vllm_gr.v1.worker.cuda.slice_order_cache import prepare_slice_cache
            from vllm_gr.v1.worker.lm_head_cache import _refresh_head_cache

            # Kernel-format updates can bypass the quant method's post-load
            # hook. Existing adapters keep the original projection storage.
            head = getattr(self.get_model(), "lm_head", None)
            if head is not None:
                _refresh_head_cache(head, head)
            prepare_slice_cache(self)

    def sample_gr_stage(self, grammar_output=None):
        return self._gr_gpu_stage_runner.sample(grammar_output)

    def needs_cudagraph_capture(self) -> bool:
        if super().needs_cudagraph_capture():
            return True
        runtime = getattr(self, "_gr_v2_runtime", None)
        return (runtime is None or runtime.startup_failures is None) and bool(
            resources.startup_decode_batches(self)
        )

    def _try_prepare_gr_prefill_inputs(
        self,
        scheduler_output: Any,
        batch_req_state: Any,
        batch_desc: Any,
        num_active_loras: int,
    ) -> InputBatch | None:
        del num_active_loras
        if (
            self.device.type != "cuda"
            or not batch_req_state.has_prefill
            or scheduler_output.scheduled_spec_decode_tokens
            or self.model_state.num_new_sampled_tokens_per_step != 1
            or self.fast_prefill is not None
            or self.model_config.rswa_window is not None
            or self.pcp_manager is not None
            or getattr(scheduler_output, "mamba_prefill_checkpoints", None)
        ):
            return None
        num_tokens = batch_req_state.num_tokens
        if num_tokens <= 0:
            return None
        num_tokens_after_padding = max(num_tokens, batch_desc.num_tokens)
        req_ids = batch_req_state.req_ids
        num_reqs = len(req_ids)
        num_reqs_padded = batch_desc.num_reqs or num_reqs
        if not (1 <= num_reqs <= num_reqs_padded <= self.max_num_reqs):
            return None
        runtime = resources.get_v2_runtime(self)
        prefill_inputs = runtime.prefill_inputs
        if (
            prefill_inputs is None
            or prefill_inputs.max_num_reqs != self.max_num_reqs
            or prefill_inputs.device != self.device
        ):
            prefill_inputs = GRPrefillInputBuffers(self.max_num_reqs, self.device)
            runtime.prefill_inputs = prefill_inputs

        idx_mapping_np = batch_req_state.idx_mapping_np
        num_scheduled_tokens_np = batch_req_state.num_scheduled_tokens
        (
            idx_mapping,
            staging_qsl,
            query_start_loc_np,
            cu_num_logits,
            expanded_local_pos,
        ) = prefill_inputs.stage_and_upload(
            idx_mapping_np,
            num_scheduled_tokens_np,
            num_tokens,
            num_reqs_padded,
        )
        # Keep logits_indices freshly allocated so callers retaining a prior
        # step's indices never alias across reused request slots.
        logits_indices = torch.empty(num_reqs, dtype=torch.int64, device=self.device)
        if not prepare_gr_prefill_inputs_cuda(
            input_ids=self.input_buffers.input_ids,
            positions=self.input_buffers.positions,
            seq_lens=self.input_buffers.seq_lens,
            query_start_loc_out=self.input_buffers.query_start_loc,
            logits_indices=logits_indices,
            is_padding=self.input_buffers.is_padding,
            next_prefill_tokens=self.req_states.next_prefill_tokens,
            idx_mapping=idx_mapping,
            staging_qsl=staging_qsl,
            all_token_ids=self.req_states.all_token_ids.gpu,
            prefill_len=self.req_states.prefill_len.gpu,
            num_computed_tokens=self.req_states.num_computed_tokens.gpu,
            last_sampled_tokens=self.req_states.last_sampled_tokens,
            max_num_reqs=self.max_num_reqs,
            num_tokens=num_tokens,
            num_tokens_after_padding=num_tokens_after_padding,
            fill_is_padding=bool(envs.VLLM_MOE_SKIP_PADDING),
        ):
            return None

        cu_num_logits_np: np.ndarray[Any, Any] = np.arange(num_reqs + 1, dtype=np.int32)
        num_computed_tokens_np = self.req_states.num_computed_tokens_np[idx_mapping_np]
        seq_lens_cpu_upper_bound_np: np.ndarray[Any, Any] = np.zeros(
            num_reqs_padded, dtype=np.int32
        )
        np.add(
            num_computed_tokens_np,
            num_scheduled_tokens_np,
            out=seq_lens_cpu_upper_bound_np[:num_reqs],
        )
        seq_lens_cpu_upper_bound = torch.from_numpy(seq_lens_cpu_upper_bound_np)
        return InputBatch(
            req_ids=req_ids,
            num_reqs=num_reqs,
            num_reqs_after_padding=num_reqs_padded,
            idx_mapping=idx_mapping,
            idx_mapping_np=idx_mapping_np,
            expanded_idx_mapping=idx_mapping,
            expanded_local_pos=expanded_local_pos,
            num_scheduled_tokens=num_scheduled_tokens_np,
            num_tokens=num_tokens,
            num_tokens_after_padding=num_tokens_after_padding,
            num_draft_tokens=0,
            num_draft_tokens_per_req=None,
            num_admitted_draft_tokens=None,
            query_start_loc=self.input_buffers.query_start_loc[: num_reqs_padded + 1],
            query_start_loc_np=query_start_loc_np,
            seq_lens=self.input_buffers.seq_lens[:num_reqs_padded],
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            dcp_local_seq_lens=None,
            num_computed_tokens_np=num_computed_tokens_np,
            prefill_len_np=batch_req_state.prefill_len_np,
            num_computed_prefill_tokens_np=batch_req_state.num_computed_prefill_tokens_np,
            is_prefilling_np=batch_req_state.is_prefilling_np,
            has_prefill=True,
            prefill_runs_as_decode_np=batch_req_state.prefill_runs_as_decode_np,
            decode_graph_eligible=batch_req_state.decode_graph_eligible,
            max_seq_len_np=batch_req_state.max_seq_len_np,
            input_ids=self.input_buffers.input_ids[:num_tokens_after_padding],
            positions=self.input_buffers.positions[:num_tokens_after_padding],
            is_padding=self.input_buffers.is_padding[:num_tokens_after_padding],
            logits_indices=logits_indices,
            cu_num_logits=cu_num_logits,
            cu_num_logits_np=cu_num_logits_np,
            has_structured_output_reqs=scheduler_output.has_structured_output_requests,
            prompt_lens=None,
            fast_prefill=None,
            max_query_len=None,
            mamba_prefill_checkpoints=None,
        )

    def prepare_inputs(
        self,
        scheduler_output: Any,
        batch_req_state: Any,
        batch_desc: Any,
        num_active_loras: int,
    ) -> InputBatch:
        runtime = getattr(self, "_gr_v2_runtime", None)
        if runtime is not None and runtime.prefill_fast_path_active:
            fast = self._try_prepare_gr_prefill_inputs(
                scheduler_output, batch_req_state, batch_desc, num_active_loras
            )
            if fast is not None:
                return fast
        return super().prepare_inputs(
            scheduler_output, batch_req_state, batch_desc, num_active_loras
        )

    def capture_gr_startup(self, allow_eager_fallback: bool, *, profile_only: bool = False) -> bool:
        return resources.capture_multibatch_forward(
            self, allow_eager_fallback=allow_eager_fallback, profile_only=profile_only
        )
