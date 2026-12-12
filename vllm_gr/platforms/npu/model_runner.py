# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Owned eager NPU ModelRunner V2 using native vLLM model and scheduler contracts."""

from __future__ import annotations

import gc
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import torch

from .input_batch import RequestState, prepare_input_batch
from .kv_cache import PagedKVCache

if TYPE_CHECKING:
    from torch.nn import Module
    from vllm.config import ModelConfig, VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec

    from .attention import AscendAttentionMetadata


@dataclass(frozen=True)
class EagerStepOutput:
    req_ids: tuple[str, ...]
    logits: torch.Tensor | None


class AscendModelRunner:
    """Native model execution; recommendation decisions remain caller-owned."""

    def __init__(self, vllm_config: VllmConfig, device: torch.device) -> None:
        self.vllm_config = vllm_config
        self.device = device
        self.model: Module | None = None
        self.model_memory_usage = 0
        self.kv_cache: PagedKVCache | None = None
        self.requests: dict[str, RequestState] = {}
        self._causal_mask: torch.Tensor | None = None
        self._weights_valid = False
        self._registered_layers: dict[str, Any] = {}

    @property
    def model_config(self) -> ModelConfig:
        return self.vllm_config.model_config

    def _validate_model(self) -> None:
        config = self.vllm_config.model_config
        if (
            config.hf_config.model_type not in ("qwen3", "qwen3_moe")
            or config.quantization is not None
        ):
            raise NotImplementedError(
                "Ascend V2 currently supports unquantized Qwen3 Dense and MoE models"
            )
        if config.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("Ascend V2 requires an FP16 or BF16 model")

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        from vllm.model_executor.model_loader import get_model_loader
        from vllm.model_executor.model_loader.utils import process_weights_after_loading
        from vllm.utils.mem_utils import DeviceMemoryProfiler
        from vllm.utils.torch_utils import set_default_torch_dtype

        from .ops import register_model_ops

        self._weights_valid = False
        self._validate_model()

        load_config = self.vllm_config.load_config
        if load_dummy_weights:
            load_config = replace(load_config, load_format="dummy")
        model_config = self.vllm_config.model_config
        target_device = self.device
        if load_config.device is not None:
            requested = torch.device(load_config.device)
            if requested.type != target_device.type or requested.index not in (
                None,
                target_device.index,
            ):
                raise ValueError("Ascend model loading requires the Worker device")
        register_model_ops(model_config.hf_config.model_type)
        loader = get_model_loader(load_config)
        context = self.vllm_config.compilation_config.static_forward_context
        existing_names = set(context)
        # vLLM 0.34's generic accelerator allocator is not registered by TorchNPU 2.10.
        # Keep native model creation, checkpoint loading and weight post-processing.
        try:
            with (
                DeviceMemoryProfiler(self.device) as profile,
                set_default_torch_dtype(model_config.dtype),
            ):
                with target_device:
                    model = loader.create_model(
                        vllm_config=self.vllm_config, model_config=model_config
                    )
                loader.load_weights(model, model_config)
                gc.collect()
                torch.npu.empty_cache()
                process_weights_after_loading(model, model_config, target_device)
                gc.collect()
                torch.npu.empty_cache()
                self.model = model.eval()
        finally:
            # Construction registers layers even if loading fails before self.model is set.
            self._registered_layers.update(
                (name, layer) for name, layer in context.items() if name not in existing_names
            )
        self.model_memory_usage = profile.consumed_memory
        self._weights_valid = True

    def synchronize(self):
        torch.npu.synchronize(self.device)

    def prepare_inputs(self, scheduler_output, *, decode_token_ids):
        cache = self.kv_cache
        if cache is None:
            raise RuntimeError("Ascend KV cache has not been initialized")
        return prepare_input_batch(
            self.requests,
            scheduler_output,
            decode_token_ids,
            block_size=cache.block_size,
            num_blocks=cache.num_blocks,
        )

    def get_model(self) -> Module:
        if self.model is None:
            raise RuntimeError("The Ascend model is not loaded")
        return self.model

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        from vllm.config import get_layers_from_vllm_config
        from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase

        layers = get_layers_from_vllm_config(self.vllm_config, AttentionLayerBase)
        return {
            name: spec
            for name, layer in layers.items()
            if (spec := layer.get_kv_cache_spec(self.vllm_config)) is not None
        }

    def initialize_kv_cache(self, config: KVCacheConfig) -> None:
        from vllm.v1.worker.utils import bind_kv_cache_to_layers

        cache = PagedKVCache(config, self.device)
        bind_kv_cache_to_layers(
            cache.caches, self.vllm_config.compilation_config.static_forward_context
        )
        self.kv_cache = cache

    def _mask(self) -> torch.Tensor:
        from .attention import create_causal_mask

        if self._causal_mask is None:
            self._causal_mask = create_causal_mask(self.device)
        return self._causal_mask

    def _forward_hidden(self, input_ids, position_ids, metadata):
        from vllm.config import CUDAGraphMode, set_current_vllm_config
        from vllm.forward_context import set_forward_context

        names = self.kv_cache.caches if self.kv_cache is not None else self.get_kv_cache_spec()
        attn_metadata = dict.fromkeys(names, metadata)
        slot_mapping = (
            dict.fromkeys(names, metadata.slot_mapping) if metadata.slot_mapping is not None else {}
        )
        with (
            torch.inference_mode(),
            set_current_vllm_config(self.vllm_config),
            set_forward_context(
                attn_metadata,
                self.vllm_config,
                num_tokens=len(input_ids),
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
                slot_mapping=slot_mapping,
            ),
        ):
            return self.get_model()(
                input_ids=input_ids,
                positions=position_ids,
                intermediate_tensors=None,
                inputs_embeds=None,
            )

    def _forward(
        self,
        token_ids: tuple[int, ...] | torch.Tensor,
        positions: tuple[int, ...] | torch.Tensor,
        logits_indices: tuple[int, ...],
        metadata: AscendAttentionMetadata,
        *,
        logits_projection=None,
    ) -> torch.Tensor:
        from vllm.config import set_current_vllm_config

        if not self._weights_valid:
            raise RuntimeError("Model weights are invalid; a complete model load is required")
        input_ids = (
            token_ids.to(device=self.device, dtype=torch.long)
            if isinstance(token_ids, torch.Tensor)
            else torch.tensor(token_ids, dtype=torch.long, device=self.device)
        )
        position_ids = (
            positions.to(device=self.device, dtype=torch.long)
            if isinstance(positions, torch.Tensor)
            else torch.tensor(positions, dtype=torch.long, device=self.device)
        )
        all_rows = len(logits_indices) == len(input_ids) and all(
            row == i for i, row in enumerate(logits_indices)
        )
        indices = (
            None if all_rows else torch.tensor(logits_indices, dtype=torch.long, device=self.device)
        )
        with torch.inference_mode(), set_current_vllm_config(self.vllm_config):
            hidden = self._forward_hidden(input_ids, position_ids, metadata)
            selected = hidden if indices is None else hidden.index_select(0, indices)
            logits = (
                self.get_model().compute_logits(selected)
                if logits_projection is None
                else logits_projection(selected)
            )
        if logits is None:
            raise RuntimeError("Single-rank Ascend model did not produce logits")
        return logits

    def execute_step(
        self,
        scheduler_output: SchedulerOutput,
        *,
        decode_token_ids: Mapping[str, int],
        logits_projection=None,
        output_request_ids: tuple[str, ...] | None = None,
        prepare_prefix_table=None,
    ) -> EagerStepOutput:
        """Execute the full native logical frame and return one logits row/request.

        Prefix Cache accounting and all block reservations remain native
        scheduler responsibilities. No sampling or Beam decision occurs here.
        """
        from .attention import AscendMetadataBuilder

        cache = self.kv_cache
        if cache is None:
            raise RuntimeError("Ascend KV cache has not been initialized")
        states, batch = self.prepare_inputs(scheduler_output, decode_token_ids=decode_token_ids)
        if output_request_ids is not None and output_request_ids != batch.req_ids:
            if len(output_request_ids) != len(batch.req_ids) or set(output_request_ids) != set(
                batch.req_ids
            ):
                raise ValueError(
                    "Output request IDs must be a permutation of scheduled request IDs"
                )
        if batch.req_ids and not self._weights_valid:
            raise RuntimeError("Model weights are invalid; a complete model load is required")
        cache.apply_scheduler_updates(scheduler_output)
        if not batch.req_ids:
            self.requests = states
            return EagerStepOutput((), None)
        max_blocks = max(map(len, batch.block_tables))
        block_table = torch.tensor(
            [row + (0,) * (max_blocks - len(row)) for row in batch.block_tables],
            dtype=torch.int32,
            device=self.device,
        )
        if prepare_prefix_table is not None:
            # The native Prefill table is already uploaded and maps the same
            # complete prompt pages that the following Beam Decode consumes.
            prepare_prefix_table(batch.req_ids, batch.block_tables, block_table)
        slots = torch.tensor(batch.slot_mapping, dtype=torch.int32, device=self.device)
        metadata = AscendMetadataBuilder.build_native(
            batch.query_start_loc, batch.seq_lens, block_table, slots, self._mask()
        )
        req_ids = batch.req_ids
        logits_indices = batch.logits_indices
        if output_request_ids is not None and output_request_ids != req_ids:
            # Select last hidden rows directly in logical Beam request order,
            # instead of transferring/gathering a second index after forward.
            indices_by_request = dict(zip(req_ids, logits_indices, strict=True))
            logits_indices = tuple(indices_by_request[rid] for rid in output_request_ids)
            req_ids = output_request_ids
        logits = self._forward(
            batch.token_ids,
            batch.positions,
            logits_indices,
            metadata,
            logits_projection=logits_projection,
        )
        self.requests = states
        return EagerStepOutput(req_ids, logits)

    def profile_run(self) -> None:
        """Profile memory and warm all configured compiler shapes before serving."""
        from vllm.config import CompilationMode

        config = self.vllm_config
        max_len = config.model_config.max_model_len
        total = min(
            config.scheduler_config.max_num_batched_tokens,
            max_len * config.scheduler_config.max_num_seqs,
        )
        compilation = config.compilation_config
        sizes = (
            compilation.compile_sizes or []
            if compilation.mode == CompilationMode.VLLM_COMPILE
            else []
        )
        for size in sizes:
            if type(size) is not int or not 1 <= size <= total:
                raise ValueError(f"Unsupported Ascend compile size: {size}")
        self._profile_tokens(total)
        for size in sorted(set(sizes)):
            if size != total:
                self._profile_tokens(size)

    def _profile_tokens(self, total: int) -> None:
        from .attention import AscendMetadataBuilder

        config = self.vllm_config
        num_reqs = min(config.scheduler_config.max_num_seqs, total)
        uniform, extra = divmod(total, num_reqs)
        lengths = [uniform + (i < extra) for i in range(num_reqs)]
        starts = [0]
        positions: list[int] = []
        for length in lengths:
            positions.extend(range(length))
            starts.append(starts[-1] + length)
        metadata = AscendMetadataBuilder.build_native(
            tuple(starts), tuple(lengths), None, None, self._mask()
        )
        self._forward(
            (0,) * starts[-1], tuple(positions), tuple(end - 1 for end in starts[1:]), metadata
        )
        torch.npu.synchronize(self.device)

    def _release_layer_registrations(self) -> None:
        if not self._registered_layers:
            return
        context = self.vllm_config.compilation_config.static_forward_context
        for name, layer in self._registered_layers.items():
            if context.get(name) is layer:
                del context[name]
        self._registered_layers.clear()

    def shutdown(self) -> None:
        self._weights_valid = False
        with ExitStack() as cleanup:
            cleanup.callback(setattr, self, "model", None)
            cleanup.callback(setattr, self, "_causal_mask", None)
            cleanup.callback(self.requests.clear)
            cleanup.callback(self._release_layer_registrations)
            if self.kv_cache is not None:
                cleanup.callback(setattr, self, "kv_cache", None)
                context = self.vllm_config.compilation_config.static_forward_context
                for name in self.kv_cache.caches:
                    if (layer := self._registered_layers.get(name, context.get(name))) is not None:
                        cleanup.callback(layer.bind_kv_cache, torch.empty(0))
