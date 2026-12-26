# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Worker-owned ACL Graphs for GR Prefill and Beam Decode only."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from typing import TYPE_CHECKING

import torch

from ..attention.metadata import AscendAttentionMetadata, BeamDecodeMetadata
from ..beam.runner import beam_capacity
from ..beam.state import PackedSuffixKV
from . import _cleanup_on_graph_error
from .decode import DecodeGraph, DecodeGraphMixin, PiecewiseDecode
from .prefill import PrefillGraph, PrefillGraphMixin, parse_bsnd_specs

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheLayerConfig


@contextmanager
def super_kernel_scope(enabled):
    if not enabled:
        yield
        return
    begin = getattr(torch.npu, "super_kernel_scope_begin", None)
    end = getattr(torch.npu, "super_kernel_scope_end", None)
    if not callable(begin) or not callable(end):
        raise RuntimeError("The current TorchNPU runtime does not provide SuperKernel capture")
    begin("full_model")
    try:
        yield
    finally:
        end("full_model")


class AscendGraphManager(PrefillGraphMixin, DecodeGraphMixin):
    """Startup capture, runtime replay-only, with exact Beam geometry."""

    def __init__(self, runner, gr, options):
        self.runner = runner
        self.device = runner.device
        self.gr = gr
        self.options = options
        config = runner.vllm_config
        max_context = config.model_config.max_model_len
        scheduler = config.scheduler_config
        max_tokens = scheduler.max_num_batched_tokens
        self.max_batch, _ = beam_capacity(gr, scheduler)
        self.batch_sizes = tuple(b for b in gr.deployment.beam_batch_sizes if b <= self.max_batch)
        self.max_kvlen = min(max_context, gr.deployment.prefill_kv_bound or max_context)
        self.steps = max(0, gr.beam_max_decode_steps - 1)
        self.piecewise_shape = self._piecewise_shape(config)
        self.piecewise: PiecewiseDecode | None = None
        widths = set(gr.beam_graph_widths or ())
        if gr.beam_graph_active:
            widths.add(gr.beam_max_width)
        self.decode_shapes = tuple(
            (batch, width)
            for batch in reversed(self.batch_sizes)
            for width in sorted(widths, reverse=True)
            if gr.beam_graph_active and self.steps and batch * width <= max_tokens
        )
        if gr.deployment.prefill_graph_enabled:
            from vllm_gr.v1.worker.prefill_graph_common import get_default_buckets

            limit = min(max_tokens, self.max_batch * self.max_kvlen)
            configured = get_default_buckets(config)
            tnd_buckets = {min(value, limit) for value in configured}
            legacy_limit = min(max_tokens, max_context)
            legacy_buckets = {min(value, legacy_limit) for value in configured}
            # Smaller captures can still be needed when TND padding must fit one request.
            tnd_buckets.update(bucket for bucket in legacy_buckets if bucket <= limit)
            self.buckets = tuple(sorted(tnd_buckets))
            bsnd_buckets = tnd_buckets | legacy_buckets
            self.bsnd_specs = tuple(
                (tokens, batch)
                for tokens, batch in parse_bsnd_specs(
                    gr.deployment.npu_bsnd_capture_specs, bsnd_buckets
                )
                if batch in self.batch_sizes and tokens // batch <= self.max_kvlen
            )
        else:
            self.buckets = ()
            self.bsnd_specs = ()
        self.cols = (max_context + 127) // 128
        # ScatterPaKvCache requires unique, nonnegative slots. Extra pages
        # are private to graph padding and never visible to the scheduler.
        self.extra_blocks = (max(self.buckets) + 127) // 128 + self.max_batch if self.buckets else 0
        self.decode = {}
        self.prefill = {}
        self.pool = None
        self.capture_stream = None
        self.update_stream = None
        self.replays = {"decode": 0, "TND": 0, "BSND": 0}
        self.last_prefill_replay: tuple[str, int] | None = None
        if self.piecewise_shape is not None:
            self.replays["piecewise_decode"] = 0
        self.misses = 0
        self.decode_fallbacks = 0
        self.captured = False
        self._task_update_error = None
        self._static_kernel_initialized = False
        self._profile_cache_restore: ExitStack | None = None

    def _piecewise_shape(self, config):
        compilation = getattr(config, "compilation_config", None)
        mode = getattr(compilation, "cudagraph_mode", None)
        if (
            self.gr.beam_graph_active
            or not self.steps
            or config.model_config.max_model_len <= self.steps
            or compilation is None
            or mode is None
            or not mode.has_piecewise_cudagraphs()
            or not compilation.is_attention_compiled_piecewise()
            or getattr(config, "lora_config", None) is not None
            or getattr(config, "speculative_config", None) is not None
        ):
            return None
        from vllm_gr.models import projection_capabilities

        batch, width = self.gr.beam_graph_batch_size, self.gr.beam_max_width
        if (
            width is None
            or batch not in self.batch_sizes
            or batch * width > config.scheduler_config.max_num_batched_tokens
            or batch * width not in (compilation.cudagraph_capture_sizes or ())
            or not projection_capabilities(self.runner.get_model()).piecewise_capture
        ):
            return None
        return batch, width

    def _has_capture_shapes(self) -> bool:
        return bool(self.decode_shapes or self.bsnd_specs or self.buckets or self.piecewise_shape)

    def startup_plan_factors(self) -> dict[str, object]:
        """Include the resolved graph shapes used by the memory probe."""
        return {
            "decode_shapes": self.decode_shapes,
            "piecewise_shape": self.piecewise_shape,
            "bsnd_specs": self.bsnd_specs,
            "tnd_buckets": self.buckets,
            "max_batch": self.max_batch,
            "max_kvlen": self.max_kvlen,
            "steps": self.steps,
            "cols": self.cols,
            "extra_blocks": self.extra_blocks,
            "options": self.options,
        }

    def _has_graph_resources(self) -> bool:
        return (
            self.pool is not None
            or self.capture_stream is not None
            or self.update_stream is not None
            or bool(self.decode or self.prefill)
            or self.piecewise is not None
            or self._profile_cache_restore is not None
        )

    @torch.inference_mode()
    def reserved_bytes(self, configs: dict[str, KVCacheLayerConfig]) -> int:
        """Budget private KV pages separately from the measured graph allocations."""
        if not self._has_capture_shapes():
            return 0
        if self.runner.kv_cache is not None or self.captured or self._has_graph_resources():
            raise RuntimeError("Ascend graph profiling requires unallocated KV and no live graphs")

        from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup

        from ..attention.kv_cache import PagedKVCache

        if not configs:
            raise ValueError("Ascend graph profiling requires KV layers")
        first = next(iter(configs.values()))
        if any(layer != first for layer in configs.values()):
            raise NotImplementedError("Ascend graph profiling requires homogeneous KV layers")
        group = KVCacheGroup.from_layers(configs)
        config = KVCacheConfig(
            num_blocks=0,
            kv_cache_tensors=[],
            kv_cache_groups=[group],
            kv_cache_layout=self.runner.vllm_config.cache_config.kv_cache_layout,
        )
        # Decode-only profiling needs a dummy page, but persistent KV does not.
        scratch = self.extra_blocks * group.page_size_bytes
        layers = self.runner.vllm_config.compilation_config.static_forward_context
        # Keep temporary bindings alive until close() has synchronized the device.
        restore = self._profile_cache_restore = ExitStack()
        restore.callback(setattr, self.runner, "kv_cache", None)
        with _cleanup_on_graph_error(self.close):
            self.runner.kv_cache = PagedKVCache(
                config, self.device, extra_blocks=max(1, self.extra_blocks)
            )
            for name in configs:
                layer = layers[name]
                restore.callback(layer.bind_kv_cache, layer.kv_cache)
                layer.bind_kv_cache(self.runner.kv_cache.caches[name])
            self.runner.synchronize()
            torch.npu.empty_cache()
            before = torch.npu.mem_get_info(self.device)[0]
            # Includes FULL Decode banks, graph pools and Prefill workspaces.
            self._capture_graphs()
            self.runner.synchronize()
            graph_bytes = max(0, before - torch.npu.mem_get_info(self.device)[0])
        self.close()
        return scratch + graph_bytes

    @torch.inference_mode()
    def capture_startup(self):
        if self.captured:
            return bool(self.decode or self.prefill or self.piecewise)
        if self._has_graph_resources():
            self.close()
        if not self._has_capture_shapes():
            self.captured = True
            return False
        if self.runner.kv_cache is None:
            raise RuntimeError("Ascend graph capture requires persistent KV")
        with _cleanup_on_graph_error(self.close):
            self._capture_graphs()
        self.captured = True
        return bool(self.decode or self.prefill or self.piecewise)

    def _capture_graphs(self):
        self.pool = torch.npu.graph_pool_handle()
        self.capture_stream = torch.npu.Stream(device=self.device)
        self.update_stream = torch.npu.Stream(device=self.device)
        for batch, width in self.decode_shapes:
            self._capture_decode(batch, width)
        self._capture_piecewise_decode()
        for total, batch in self.bsnd_specs:
            self._capture_prefill("BSND", total, batch)
        # TND replays are serialized on the serving stream. Capture the largest
        # bucket first so smaller graphs can reuse its fixed-address FIA scratch.
        shared_workspaces: list[torch.Tensor] = []
        for total in reversed(self.buckets):
            self._capture_prefill(
                "TND", total, min(total, self.max_batch), shared_workspaces=shared_workspaces
            )

    def _capture_piecewise_decode(self):
        if self.piecewise_shape is None:
            return
        from .piecewise import BeamPiecewiseDescriptor, capture_piecewise

        batch, width = self.piecewise_shape
        rows = batch * width
        cache = self.runner.kv_cache
        assert cache is not None
        bank = PackedSuffixKV.from_cache(cache.caches, batch, width, 1, self.device)
        # The first Decode position is zero-based. Leave room for all Decode steps.
        max_prefix = self.runner.vllm_config.model_config.max_model_len - self.steps
        prefix = min(cache.block_size, self.max_kvlen, max_prefix)
        metadata = BeamDecodeMetadata(
            torch.zeros((batch, 1), dtype=torch.int32, device=self.device),
            torch.full((batch,), prefix, dtype=torch.int32, device=self.device),
            bank.caches,
            0,
        )
        entry = PiecewiseDecode(
            BeamPiecewiseDescriptor(rows),
            torch.zeros(rows, dtype=torch.long, device=self.device),
            torch.full((rows,), prefix, dtype=torch.long, device=self.device),
        )
        self.piecewise = entry
        self.runner._forward_hidden(entry.ids, entry.positions, metadata, use_compiled=True)
        self.runner.synchronize()
        with capture_piecewise(entry.descriptor, self.pool):
            self.runner._forward_hidden(
                entry.ids, entry.positions, metadata, piecewise=entry.descriptor
            )
        self.runner.synchronize()
        entry.ready = True

    def _capture(self, entry, metadata: AscendAttentionMetadata | BeamDecodeMetadata):
        assert self.capture_stream is not None

        def forward():
            # Run the same optimized FX fragments for warmup and FULL capture.
            # No piecewise descriptor: the outer ACL graph owns replay, while
            # the compiler can still fuse QKV split, Q/K RMSNorm and RoPE.
            return self.runner._forward_hidden(
                entry.ids, entry.positions, metadata, use_compiled=True
            )

        serving = torch.npu.current_stream()
        self.capture_stream.wait_stream(serving)
        with torch.npu.stream(self.capture_stream):
            self._warm_capture(forward)
            self.capture_stream.synchronize()
            entry.graph = torch.npu.NPUGraph()
            super_kernel = self.options.get("enable_super_kernel", False)
            if super_kernel and not callable(getattr(entry.graph, "super_kernel_optimize", None)):
                raise RuntimeError(
                    "The current TorchNPU runtime does not provide SuperKernel optimization"
                )
            if isinstance(entry, PrefillGraph):
                entry.capturing = True
            try:
                with torch.npu.graph(entry.graph, pool=self.pool, stream=self.capture_stream):
                    with super_kernel_scope(super_kernel):
                        output = forward()
                if super_kernel:
                    from ..compilation.compiler import SUPER_KERNEL_OPTIONS

                    entry.graph.super_kernel_optimize(optimize_options=SUPER_KERNEL_OPTIONS)
            finally:
                if isinstance(entry, PrefillGraph):
                    entry.capturing = False
        serving.wait_stream(self.capture_stream)
        self.runner.synchronize()
        entry.output = output

    def _warm_capture(self, forward):
        from vllm.config import CompilationMode

        # npugraph_ex handles static kernels for compiled fragments itself.
        compilation = self.runner.vllm_config.compilation_config
        if not self.options.get("enable_static_kernel", False) or (
            compilation.mode == CompilationMode.VLLM_COMPILE
        ):
            for _ in range(2):
                forward()
            return

        import os

        from vllm import envs

        from ..compilation.compiler import SUPER_KERNEL_OPTIONS, load_static_kernel

        os.environ.setdefault("LOCAL_WORLD_SIZE", "1")
        static_kernel = load_static_kernel()

        if not getattr(static_kernel, "_use_process_isolation", False):
            raise RuntimeError("Static Kernel requires the isolated TorchNPU compilation runtime")
        collected = False

        def collect():
            nonlocal collected
            forward()
            self.runner.synchronize()
            collected = True

        self._static_kernel_initialized = True
        static_kernel.compile_static_kernel(
            collect,
            config={
                "force_eager": True,
                "static_kernel_compile": True,
                "super_kernel_optimize": self.options.get("enable_super_kernel", False),
                "super_kernel_optimize_options": SUPER_KERNEL_OPTIONS,
                "disable_static_kernel_compile_cache": envs.VLLM_DISABLE_COMPILE_CACHE,
            },
        )
        if not collected:
            forward()

    @torch.inference_mode()
    def replay(
        self, ids, positions, metadata, *, user_kv_prefill_tokens=None, require_full_decode=False
    ):
        if self._task_update_error is not None:
            raise RuntimeError(
                "ACL Graph task update failed; restart the worker"
            ) from self._task_update_error
        if isinstance(metadata, BeamDecodeMetadata):
            if require_full_decode and metadata.prefix_lens.numel() != 1:
                return None
            if not require_full_decode and self.piecewise is not None and self.piecewise.ready:
                batch = metadata.prefix_lens.numel()
                if self.piecewise_shape == (batch, ids.numel() // batch):
                    entry = self.piecewise
                    entry.ids.copy_(ids)
                    entry.positions.copy_(positions)
                    hidden = self.runner._forward_hidden(
                        entry.ids, entry.positions, metadata, piecewise=entry.descriptor
                    )
                    self.replays["piecewise_decode"] += 1
                    return hidden
            hidden = self._replay_decode(ids, positions, metadata)
            if hidden is None and not require_full_decode:
                self.decode_fallbacks += 1
            return hidden
        return self._replay_prefill(
            ids, positions, metadata, user_kv_prefill_tokens=user_kv_prefill_tokens
        )

    def status(self):
        # TND entries are shared across logical batch sizes. BSND is a
        # separate layout and cannot establish an exact TND capture.
        tnd_bounds = {
            (bucket, batch): entry.max_kvlen
            for (layout, bucket, _), entry in self.prefill.items()
            if layout == "TND" and entry.ready
            for batch in self.batch_sizes
            if batch <= bucket and (bucket + batch - 1) // batch <= entry.max_kvlen
        }
        decode_shapes = sorted(shape for shape, entry in self.decode.items() if entry.ready)
        piecewise_shape = (
            self.piecewise_shape if self.piecewise is not None and self.piecewise.ready else None
        )
        prefill_shapes = sorted(shape for shape, entry in self.prefill.items() if entry.ready)
        status = {
            "mode": "acl_graph" if decode_shapes or prefill_shapes or piecewise_shape else "eager",
            "decode_shapes": decode_shapes,
            "full_dispatches": self.replays["decode"],
            "fallbacks": self.decode_fallbacks,
            "decode_mode": "xllm",
            "prefill_shapes": prefill_shapes,
            "gr_prefill_captures": sorted(tnd_bounds),
            "gr_prefill_kv_bounds": {
                f"{bucket}:{batch}": bound for (bucket, batch), bound in tnd_bounds.items()
            },
            "max_kvlen": self.max_kvlen,
            "replays": dict(self.replays),
            "misses": self.misses,
        }
        if self.piecewise is not None and self.piecewise.ready:
            from .piecewise import piecewise_capture_count, piecewise_fragment_replays

            status.update(
                piecewise_decode_shape=self.piecewise_shape,
                piecewise_fragments=piecewise_capture_count(self.piecewise.descriptor),
                piecewise_fragment_replays=piecewise_fragment_replays(self.piecewise.descriptor),
            )
        return status

    def _reset_graphs(self):
        with ExitStack() as cleanup:
            if self._static_kernel_initialized:
                from ..compilation.compiler import load_static_kernel

                cleanup.callback(load_static_kernel().uninstall_static_kernel)
            entries: tuple[DecodeGraph | PrefillGraph, ...] = (
                *self.decode.values(),
                *self.prefill.values(),
            )
            for entry in entries:
                if entry.graph is not None:
                    cleanup.callback(entry.graph.reset)
            if self.piecewise is not None:
                from .piecewise import release_piecewise

                cleanup.callback(release_piecewise, self.piecewise.descriptor, synchronized=True)

    def close(self):
        if self._has_graph_resources():
            # If synchronization fails, keep all bindings for a later shutdown.
            self.runner.synchronize()
        try:
            self._reset_graphs()
        finally:
            self.piecewise = None
            self.decode.clear()
            self.prefill.clear()
            self.pool = self.capture_stream = self.update_stream = None
            self.captured = False
            self._static_kernel_initialized = False
            if self._profile_cache_restore is not None:
                restore, self._profile_cache_restore = self._profile_cache_restore, None
                restore.close()
                torch.npu.empty_cache()
