# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""ModelRunner V2 GPU wrappers for beam_search (persistent GR stage path).

GR specializes execution, sampling and capture. Request registration and input
preparation use the native ModelRunner V2. Ordinary generate dispatches and
sampling also stay on the native path.
"""

from __future__ import annotations

import gc
from collections.abc import Callable
from functools import wraps
from typing import Any

import torch
from vllm.logger import init_logger

from vllm_gr.v1.worker import gr_execution, gr_gc
from vllm_gr.v1.worker.cuda.v2 import gpu_model_runner_v2_resources as v2_resources
from vllm_gr.v1.worker.gr_context import (
    _get_gr_config,
)
from vllm_gr.v1.worker.model_runner_contracts import (
    _WORKER_EXECUTE_PATCH_MARKER,
    _WORKER_V2_SAMPLE_TOKENS_PATCH_MARKER,
)

logger = init_logger(__name__)

_WORKER_V2_GRAPH_PATCH_MARKER = "_vllm_gr_beam_capture_v2_patch"
_WORKER_V2_KV_PATCH_MARKER = "_vllm_gr_beam_kv_v2_patch"
_WORKER_V2_PROFILE_PATCH_MARKER = "_vllm_gr_beam_profile_v2_patch"


def configure_vocab_slice(runner: Any, backend: Any) -> None:
    """Bind processors on model load only. Reload candidates cannot mutate live weights."""
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    from vllm_gr.v1.worker.model_runner_patch import _runner_vocab_size

    parallel = getattr(runner.vllm_config, "parallel_config", None)
    if getattr(parallel, "tensor_parallel_size", 1) != 1:
        # Preserve the full-logits collective on every rank, including reloads.
        backend.disable_vocab_slice()
    if getattr(runner, "constraint_backend", None) is not None:
        return
    window = backend.vocab_slice
    if window == (0, _runner_vocab_size(runner)):
        window = None
    processors = tuple(m for m in runner.model.modules() if isinstance(m, LogitsProcessor))
    runner._gr_vocab_slice_processors = processors
    for processor in processors:
        processor._gr_vocab_slice = window


def prewarm_replacement(runner: Any, candidate: Any) -> None:
    from vllm_gr.config import GRConfig, resolve_candidate_width
    from vllm_gr.v1.worker.cuda.streaming_constrained_head import (
        prewarm_streaming_constrained_head,
    )

    config = GRConfig.from_vllm_config(runner.vllm_config)
    if config.beam_max_width is not None:
        prewarm_streaming_constrained_head(runner, candidate, resolve_candidate_width(config))


def _warmup_constraint_backend(runner: Any, backend: Any) -> None:
    from vllm_gr.config import ConstraintBackendKind

    if backend.info.backend is ConstraintBackendKind.CUDA:
        configure_vocab_slice(runner, backend)
        backend.warmup_stage_topk(runner.model_config.dtype)
        head_dtype = getattr(runner.model_config, "head_dtype", None)
        if head_dtype is not None and head_dtype != runner.model_config.dtype:
            backend.warmup_stage_topk(head_dtype)


def make_patched_execute_model_v2(
    _orig_execute_model: Callable[..., Any],
) -> Callable[..., Any]:
    """Slim execute_model wrapper for the V2 ModelRunner (beam_search only).

    Refactor design §4.2: under V2 the beam surface is the persistent GR
    stage path; the LEGACY ``beam_data`` frame stack (M1 remap / M2 inline
    sample / session refresh) is not supported.  The
    wrapper therefore:

    - dispatches retirement and stage control frames (shared helpers);
    - FAILS FAST on a ``beam_data`` frame — the historical alternative was a
      silent wrong-beam-results mode when the retired V1/V2 flag resolved
      differently than the patch layer assumed (ISSUES §1.1); a loud error
      names the remediation (configure gr.beam_width);

    Everything else is the untouched native ``execute_model``.
    """
    if getattr(_orig_execute_model, _WORKER_EXECUTE_PATCH_MARKER, False):
        return _orig_execute_model

    @wraps(_orig_execute_model)
    def _patched_execute_model_step_v2(
        self: Any, scheduler_output: Any, *args: Any, **kwargs: Any
    ) -> Any:
        retirement = gr_execution._dispatch_retirement_frame(self, scheduler_output)
        if retirement is not None:
            return retirement

        stage = gr_execution._dispatch_stage_frame(
            self,
            scheduler_output,
            _orig_execute_model,
            *args,
            **kwargs,
        )
        if stage is not gr_execution._NOT_A_STAGE_FRAME:
            return stage

        if getattr(scheduler_output, "beam_data", {}):
            raise ValueError(
                "legacy beam_data frames are not supported under ModelRunnerV2; "
                "configure gr.beam_width and submit through beam_search()"
            )

        finished = getattr(scheduler_output, "finished_req_ids", ())
        if finished:
            if getattr(self, "_gr_ready", False):
                self.cancel_finished_gr(finished)
        return _orig_execute_model(self, scheduler_output, *args, **kwargs)

    @wraps(_orig_execute_model)
    def patched_execute_model_v2(
        self: Any, scheduler_output: Any, *args: Any, **kwargs: Any
    ) -> Any:
        # Same quiescent-boundary tracking as the V1 wrapper: the GC-freeze
        # daemon waits for in-flight executions to drain before collecting.
        gr_gc._enter_worker_execute()
        try:
            return _patched_execute_model_step_v2(self, scheduler_output, *args, **kwargs)
        finally:
            gr_gc._exit_worker_execute()

    setattr(patched_execute_model_v2, _WORKER_EXECUTE_PATCH_MARKER, True)
    return patched_execute_model_v2


def make_patched_sample_tokens_v2(
    _orig_sample_tokens: Callable[..., Any],
) -> Callable[..., Any]:
    """Attach a worker beam decision produced during async sampling (V2)."""
    if getattr(_orig_sample_tokens, _WORKER_V2_SAMPLE_TOKENS_PATCH_MARKER, False):
        return _orig_sample_tokens

    @wraps(_orig_sample_tokens)
    def patched_sample_tokens(self: Any, grammar_output: Any, *args: Any, **kwargs: Any) -> Any:
        # Persistent GR stage execution (beam_search contract): the stage
        # runner produced the dispatch's outputs on the compute stream and
        # owns the async D2H; bypass the native sampler entirely (V1 parity
        # with make_patched_sample_tokens_gpu).
        stage_runner = getattr(self, "_gr_gpu_stage_runner", None)
        if stage_runner is not None and stage_runner.pending is not None:
            return stage_runner.sample(grammar_output)
        # No legacy beam_data frame under V2 (fail-fast in the slim execute
        # wrapper); ordinary frames sample natively.
        return _orig_sample_tokens(self, grammar_output, *args, **kwargs)

    setattr(patched_sample_tokens, _WORKER_V2_SAMPLE_TOKENS_PATCH_MARKER, True)
    return patched_sample_tokens


def make_patched_initialize_kv_cache_v2(original: Any) -> Any:
    """Publish the GR plan before the native profiler snapshots its manager."""
    if getattr(original, _WORKER_V2_KV_PATCH_MARKER, False):
        return original

    @wraps(original)
    def initialize_kv_cache(self: Any, *args: Any, **kwargs: Any) -> Any:
        if getattr(self, "_gr_beam_kv_cache_mapping", None) is not None:
            # Reinitialization must drain borrowers before native cache replacement.
            v2_resources.close_v2_runtime(self)
        beam_enabled = _get_gr_config(self).beam_max_width is not None
        model_spec = None
        if beam_enabled and getattr(self.model_config, "is_hybrid", False):
            from vllm_gr.config.execution import validate_gr_execution_runtime
            from vllm_gr.v1.beam.admission import verify_hybrid_beam_limits

            model_spec = verify_hybrid_beam_limits(self.vllm_config)
            validate_gr_execution_runtime(self.vllm_config, execution_mode="prefill_only")
        result = original(self, *args, **kwargs)
        if beam_enabled:
            from vllm_gr.v1.worker.cuda.v2.gpu_prefill_graph_runner_v2 import (
                install_prefill_graph_manager_v2,
            )

            install_prefill_graph_manager_v2(self)
        if model_spec is not None:
            from vllm_gr.v1.beam.kv_cache_mapping import get_beam_kv_cache_mapping

            mapping = get_beam_kv_cache_mapping(model_spec, self.kv_cache_config)
            v2_resources.bind_beam_kv_cache(self, model_spec, mapping)
        return result

    setattr(initialize_kv_cache, _WORKER_V2_KV_PATCH_MARKER, True)
    return initialize_kv_cache


def make_patched_profile_cudagraph_memory_v2(original: Any) -> Any:
    """Keep native temporary KV/pool orchestration and retire GR resources too."""
    if getattr(original, _WORKER_V2_PROFILE_PATCH_MARKER, False):
        return original

    @wraps(original)
    def profile_cudagraph_memory(self: Any, *args: Any, **kwargs: Any) -> Any:
        if _get_gr_config(self).beam_max_width is None:
            return original(self, *args, **kwargs)
        # Profiling is a startup operation. Never discard a serving owner or
        # a graph bound to the real KV cache if called out of order.
        if (
            getattr(self, "_gr_gpu_stage_runner", None) is not None
            or getattr(self, "_beam_decode_graph", None) is not None
            or getattr(self, "_gr_beam_kv_cache_mapping", None) is not None
        ):
            raise RuntimeError("V2 graph memory profiling requires an unbound GR runtime")
        context = getattr(self, "_beam_context", None)
        try:
            return original(self, *args, **kwargs)
        finally:
            # Native teardown has dropped its KV/Prefill bindings. GR Decode
            # retains attention metadata and inputs until these owners close.
            v2_resources.close_v2_runtime(self)
            if context is None and hasattr(self, "_beam_context"):
                del self._beam_context
            gc.collect()
            torch.accelerator.empty_cache()

    setattr(profile_cudagraph_memory, _WORKER_V2_PROFILE_PATCH_MARKER, True)
    return profile_cudagraph_memory


def make_patched_capture_model_v2(_orig_capture_model: Any) -> Any:
    """Install the Prefill plan, run native capture, then capture Beam Decode."""
    if getattr(_orig_capture_model, _WORKER_V2_GRAPH_PATCH_MARKER, False):
        return _orig_capture_model

    @wraps(_orig_capture_model)
    def patched_capture_model(self: Any, *args: Any, **kwargs: Any) -> Any:
        profile_only = kwargs.get("profile_only", False)
        # The Engine admits only beam_search for V2 Beam engines. The
        # execution layer checks whether Beam is enabled, not its protocol.
        if _get_gr_config(self).beam_max_width is not None:
            from vllm_gr.v1.attention.backends.beam_prefix_calibrate import (
                ensure_prefix_calibration,
            )
            from vllm_gr.v1.worker.cuda.v2.gpu_prefill_graph_runner_v2 import (
                GRPrefillCudaGraphManager,
                install_prefill_graph_manager_v2,
            )

            install_prefill_graph_manager_v2(self)
            # Destroy temporary calibration graphs before Prefill captures a
            # cuBLAS workspace on a stream they may reuse. Decode startup
            # consumes the same worker-local result, even without profiling.
            if v2_resources.startup_decode_batches(self):
                with torch.inference_mode():
                    ensure_prefix_calibration(self)
            manager = self.cudagraph_manager
            if profile_only and isinstance(manager, GRPrefillCudaGraphManager):
                # GR's token/request grid has nonuniform per-graph costs.
                # Measure the full GR plan in the native throwaway pool
                # rather than extrapolating two FULL samples. Leave its sample list
                # empty so native extrapolation returns the measured total.
                manager._max_full_descs_to_capture = None
                manager._capture_mem_samples = None
            res = _orig_capture_model(self, *args, **kwargs)

            before_decode = torch.accelerator.get_memory_info()[0]
            self.capture_gr_startup(True, profile_only=profile_only)
            decode_bytes = before_decode - torch.accelerator.get_memory_info()[0]
            res += decode_bytes
            logger.info(
                "GR V2 graph memory (%s): Decode and fixed state %.2f GiB, "
                "Prefill plus Decode %.2f GiB",
                "profile" if profile_only else "actual",
                decode_bytes / (1 << 30),
                res / (1 << 30),
            )
        else:
            # No Beam resources configured: preserve ordinary native V2.
            res = _orig_capture_model(self, *args, **kwargs)

        # All applicable CUDA graphs are now captured and the serving-time
        # heap is fully built. Freeze it so long-lived post-startup objects
        # are not rescanned by gen-1/gen-2 GC during serving (V1 parity;
        # measured 29-36ms collected=0 pauses when missing).
        from vllm_gr.v1.worker.gr_gc import (
            freeze_gc_after_graph_capture,
        )

        if not profile_only:
            freeze_gc_after_graph_capture(self)
        return res

    setattr(patched_capture_model, _WORKER_V2_GRAPH_PATCH_MARKER, True)
    return patched_capture_model
