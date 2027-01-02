# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""GR ModelRunner V2, reusing vLLM request state and native graph execution."""

from functools import partialmethod

from vllm.v1.worker.gpu.model_runner import GPUModelRunner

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

    _gr_sizing = False

    def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras):
        input_batch = super().prepare_inputs(
            scheduler_output, batch_req_state, batch_desc, num_active_loras
        )
        from vllm_gr.v1.worker.cuda.v2.gpu_prefill_graph_runner_v2 import (
            GRPrefillCudaGraphManager,
        )

        manager = getattr(self, "cudagraph_manager", None)
        if isinstance(manager, GRPrefillCudaGraphManager):
            manager.prepare_replay_inputs(batch_desc, input_batch)
        return input_batch

    def prepare_attn(self, input_batch):
        tables, mappings = super().prepare_attn(input_batch)
        if self._gr_sizing and self.block_tables.redirect_writes_to_null_block:
            from vllm_gr.v1.worker.cuda.v2.gdn_prefill import prepare_sizing_slots

            prepare_sizing_slots(self, input_batch, tables)
        return tables, mappings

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

            # Kernel-format updates bypass the quant method's post-load hook.
            # The top-level head owns slice ordering and transposed weights,
            # but a wrapper such as Qwen3.5 can cache the vocabulary slice on
            # a nested head. modules() visits each shared module only once.
            model = self.get_model()
            root_head = getattr(model, "lm_head", None)
            for head in model.modules():
                if head is root_head or "_sliced_weight" in vars(head):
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

    def capture_gr_startup(self, allow_eager_fallback: bool, *, profile_only: bool = False) -> bool:
        return resources.capture_multibatch_forward(
            self, allow_eager_fallback=allow_eager_fallback, profile_only=profile_only
        )
