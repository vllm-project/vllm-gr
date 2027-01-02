# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host-side observation hooks for the vllm-gr#1136 startup diagnostic.

Not product code. ``startup_only.py`` installs these after the benchmark has
imported ``vllm_gr.entrypoints.gr`` and before the engine is constructed. Every
hook only writes a timestamped line to stderr, except ``layersync`` mode, which
adds a device synchronize after each eager Prefill attention call.

Lines (all prefixed ``DIAG1136``) that describe one Prefill FULL graph step:

    FULL_WARMUP_BEGIN    the eager warmup forward is about to be launched
    FULL_WARMUP_END      its host-side launch returned
    FULL_INPUTS_READY    the capture inputs were rebuilt after warmup, or
                         graph entry was reached without a warmup
    FULL_GRAPH_ENTER_SYNC_BEGIN / _OK   that synchronize started / returned
    LAYER_SYNC_BEGIN / _OK / _FAIL      ``layersync`` only: one attention call
"""

from __future__ import annotations

import functools
import sys
import time

_MARKER = "DIAG1136"
_INSTALLED = False


def _log(message: str) -> None:
    millis = int(time.time() * 1000)
    stamp = f"{time.strftime('%H:%M:%S', time.localtime(millis // 1000))}.{millis % 1000:03d}"
    print(f"{_MARKER} {stamp} {message}", file=sys.stderr, flush=True)


def _gib(value: int) -> str:
    return f"{value / (1 << 30):.3f}"


def _memory() -> str:
    import torch

    try:
        free, total = torch.accelerator.get_memory_info()
        allocated = torch.accelerator.memory_allocated()
        return f"free_gib={_gib(free)} total_gib={_gib(total)} allocated_gib={_gib(allocated)}"
    except Exception as error:  # noqa: BLE001
        return f"memory_unavailable={type(error).__name__}"


def install(mode: str) -> None:
    """Wrap the native and GR graph capture entry points once."""
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True

    import torch
    from vllm.v1.worker.gpu import cudagraph_utils

    from vllm_gr.v1.attention.backends.cuda import beam_attn as cuda_beam_attn
    from vllm_gr.v1.worker.cuda.v2 import gpu_prefill_graph_runner_v2 as prefill

    state = {"pass_index": 0, "eager_full": False, "layer": 0, "pending_tokens": 0, "warmed": False}

    def inputs_ready():
        _log(
            f"FULL_INPUTS_READY pass={state['pass_index']} "
            f"tokens={state['pending_tokens']} {_memory()}"
        )

    original_plan_capture = prefill.GRPrefillCudaGraphManager.capture

    @functools.wraps(original_plan_capture)
    def plan_capture(self, *args, **kwargs):
        state["pass_index"] += 1
        index = state["pass_index"]
        _log(f"GR_PREFILL_CAPTURE_BEGIN pass={index} {_memory()}")
        started = time.perf_counter()
        try:
            return original_plan_capture(self, *args, **kwargs)
        finally:
            _log(
                f"GR_PREFILL_CAPTURE_END pass={index} "
                f"host_s={time.perf_counter() - started:.3f} {_memory()}"
            )

    prefill.GRPrefillCudaGraphManager.capture = plan_capture

    original_capture = cudagraph_utils.CudaGraphManager.capture

    @functools.wraps(original_capture)
    @torch.inference_mode()
    def capture(
        self,
        create_forward_fn,
        progress_bar_desc="Capturing CUDA graphs",
        stream=None,
    ):
        if not isinstance(self, prefill.GRPrefillCudaGraphManager):
            return original_capture(self, create_forward_fn, progress_bar_desc, stream)

        def factory(desc):
            inner = create_forward_fn(desc)
            if desc.cg_mode.name != "FULL":
                return inner

            # vLLM 0.36 prepares inputs once, then prepares fresh inputs only
            # if _warmup_for_capture consumed the first set in NONE mode.
            state["pending_tokens"] = desc.num_tokens
            if state["warmed"]:
                inputs_ready()
                return inner

            def forward_fn(cg_mode):
                if cg_mode.name != "NONE" or torch.cuda.is_current_stream_capturing():
                    return inner(cg_mode)
                state["pending_tokens"] = 0
                state["eager_full"] = True
                state["layer"] = 0
                _log(
                    f"FULL_WARMUP_BEGIN pass={state['pass_index']} "
                    f"tokens={desc.num_tokens} reqs={desc.num_reqs} warmup=True "
                    f"{_memory()}"
                )
                started = time.perf_counter()
                try:
                    result = inner(cg_mode)
                    state["warmed"] = True
                    return result
                finally:
                    state["eager_full"] = False
                    _log(
                        f"FULL_WARMUP_END pass={state['pass_index']} "
                        f"tokens={desc.num_tokens} "
                        f"host_launch_s={time.perf_counter() - started:.3f} "
                        f"layers={state['layer']}"
                    )

            return forward_fn

        try:
            return original_capture(self, factory, progress_bar_desc, stream)
        finally:
            # A refused shape can return to GR before entering the graph.
            state.update(pending_tokens=0, warmed=False)

    cudagraph_utils.CudaGraphManager.capture = capture

    original_enter = torch.cuda.graph.__enter__

    @functools.wraps(original_enter)
    def graph_enter(self):
        if not state["pending_tokens"]:
            return original_enter(self)
        if not state["warmed"]:
            inputs_ready()
        state.update(pending_tokens=0, warmed=False)
        _log("FULL_GRAPH_ENTER_SYNC_BEGIN")
        try:
            result = original_enter(self)
        except BaseException as error:  # noqa: BLE001
            _log(f"FULL_GRAPH_ENTER_SYNC_FAIL type={type(error).__name__}")
            raise
        _log("FULL_GRAPH_ENTER_SYNC_OK")
        return result

    torch.cuda.graph.__enter__ = graph_enter

    hooks = "plan_capture,capture,graph_enter"
    if mode == "layersync":
        original_forward = cuda_beam_attn.CudaBeamAttentionImpl.forward

        @functools.wraps(original_forward)
        def forward(self, *args, **kwargs):
            result = original_forward(self, *args, **kwargs)
            if state["eager_full"] and not torch.cuda.is_current_stream_capturing():
                layer = kwargs.get("layer", args[0] if args else None)
                name = getattr(layer, "layer_name", None) or type(layer).__name__
                count = state["layer"]
                state["layer"] = count + 1
                _log(f"LAYER_SYNC_BEGIN pass={state['pass_index']} n={count} layer={name}")
                try:
                    torch.accelerator.synchronize()
                except BaseException as error:  # noqa: BLE001
                    _log(
                        f"LAYER_SYNC_FAIL pass={state['pass_index']} n={count} "
                        f"layer={name} type={type(error).__name__}"
                    )
                    raise
                _log(f"LAYER_SYNC_OK pass={state['pass_index']} n={count} layer={name}")
            return result

        cuda_beam_attn.CudaBeamAttentionImpl.forward = forward
        hooks += ",attention_forward"

    _log(f"INSTRUMENTED mode={mode} hooks={hooks}")
