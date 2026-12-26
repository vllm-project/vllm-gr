# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""GR ModelRunner V2, reusing vLLM request state and native graph execution."""

from functools import partialmethod
from typing import Any

from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from vllm_gr.config import GRConfig
from vllm_gr.v1.beam.batch_contracts import SUPPORTED_BEAM_BATCH_SIZES
from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import (
    _stage_graph_status,
    cancel_finished_stage,
    execute_cuda_stage,
    execute_gr_retirement,
)
from vllm_gr.v1.worker.cuda.gpu_postprocess_workspace import (
    make_load_model_with_beam_postprocess_workspace,
)
from vllm_gr.v1.worker.cuda.sid_stage_projection import (
    resolve_sid_stage_ranges,
    validate_sid_stage_head,
)
from vllm_gr.v1.worker.cuda.v2 import gpu_model_runner_v2_patch as gr
from vllm_gr.v1.worker.cuda.v2 import gpu_model_runner_v2_resources as resources
from vllm_gr.v1.worker.cuda.v2.gpu_beam_stage_runner_v2 import CudaStageHooksV2
from vllm_gr.v1.worker.model_runner_patch import (
    make_load_model_with_constraint_backend,
    make_shutdown_with_constraint_backend,
)
from vllm_gr.v1.worker.runner import load_gr_model, sample_gr_tokens


def _load_model_with_sid_stages(runner: "CudaGRModelRunnerV2", *args: Any, **kwargs: Any) -> Any:
    result = GPUModelRunner.load_model(runner, *args, **kwargs)
    gr = GRConfig.from_vllm_config(runner.vllm_config)
    runner._gr_sid_stage_ranges = None
    if gr.beam_sid_stage_vocab:
        vocab_size = validate_sid_stage_head(runner)
        ranges = gr.deployment.sid_stage_ranges
        tokenizer = None
        if ranges is None:
            from vllm.tokenizers import cached_tokenizer_from_config

            tokenizer = cached_tokenizer_from_config(runner.model_config)
        runner._gr_sid_stage_ranges = resolve_sid_stage_ranges(
            tokenizer, vocab_size, ranges, masked_token_ids=runner.model_config.masked_token_ids
        )
    return result


class CudaGRModelRunnerV2(GPUModelRunner):
    _gr_sid_stage_ranges: tuple[tuple[int, int], ...] | None = None

    execute_model = gr.make_patched_execute_model_v2(GPUModelRunner.execute_model)
    sample_tokens = sample_gr_tokens(gr.make_patched_sample_tokens_v2(GPUModelRunner.sample_tokens))
    capture_model = gr.make_patched_capture_model_v2(GPUModelRunner.capture_model)
    initialize_kv_cache = gr.make_patched_initialize_kv_cache_v2(GPUModelRunner.initialize_kv_cache)
    profile_cudagraph_memory = gr.make_patched_profile_cudagraph_memory_v2(
        GPUModelRunner.profile_cudagraph_memory
    )
    load_model = load_gr_model(
        make_load_model_with_constraint_backend(
            make_load_model_with_beam_postprocess_workspace(_load_model_with_sid_stages),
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

    def capture_gr_startup(self, allow_eager_fallback: bool, *, profile_only: bool = False) -> bool:
        return resources.capture_multibatch_forward(
            self, allow_eager_fallback=allow_eager_fallback, profile_only=profile_only
        )
