# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Native vLLM Worker lifecycle for a single Ascend A2 device."""

from __future__ import annotations

import gc
import logging
from collections.abc import Iterable
from contextlib import ExitStack
from typing import TYPE_CHECKING

import torch
from vllm.config import set_current_vllm_config
from vllm.distributed import (
    destroy_distributed_environment,
    destroy_model_parallel,
    ensure_model_parallel_initialized,
    init_distributed_environment,
)
from vllm.platforms.interface import set_assigned_physical_gpu_ids
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.worker.utils import request_memory
from vllm.v1.worker.worker_base import WorkerBase
from vllm.v1.worker.workspace import (
    init_workspace_manager,
    is_workspace_manager_initialized,
    reset_workspace_manager,
)

from .. import require_v2_model_runner
from ..platform import require_single_rank
from ..runtime.memory import npu_memory_snapshot, profile_non_kv_memory
from ..runtime.runtime import check_device, check_runtime, install_npu_allocator_compat
from .model_runner import AscendModelRunner

if TYPE_CHECKING:
    from torch.nn import Module
    from vllm.config import VllmConfig
    from vllm.tasks import SupportedTask
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheLayerConfig
    from vllm.v1.worker.worker_base import CompilationTimes

logger = logging.getLogger(__name__)


class AscendWorker(WorkerBase):
    device: torch.device | None
    # rc0 includes the PP transport in startup fingerprints. Native NPU is single-rank.
    _pp_transport: None = None

    def __init__(
        self,
        vllm_config: VllmConfig,
        local_rank: int,
        rank: int,
        distributed_init_method: str,
        is_driver_worker: bool = False,
    ) -> None:
        super().__init__(vllm_config, local_rank, rank, distributed_init_method, is_driver_worker)
        require_v2_model_runner(vllm_config)
        self.model_runner: AscendModelRunner | None = None
        self._resources = ExitStack()
        self._kv_budget: int | None = None
        self._save_kv_plan = False

    def _make_model_runner(self) -> AscendModelRunner:
        assert self.device is not None
        return AscendModelRunner(self.vllm_config, self.device)

    def _close_runner(self) -> None:
        if self.model_runner is not None:
            runner, self.model_runner = self.model_runner, None
            runner.shutdown()

    def init_device(self) -> None:
        require_single_rank(self.parallel_config)
        if self.rank != 0:
            raise ValueError("A single-rank Ascend Worker requires rank 0")
        if self.device is not None:
            raise RuntimeError("The Ascend Worker is already initialized")
        if torch.distributed.is_initialized() or is_workspace_manager_initialized():
            raise RuntimeError("The Ascend Worker requires its own distributed and workspace state")

        self._check_runtime()
        install_npu_allocator_compat()
        assigned = self.parallel_config.assigned_physical_gpu_ids
        if assigned is not None:
            set_assigned_physical_gpu_ids(assigned)
        visible_rank = self.current_platform.logical_device_id_to_visible_device_id(self.local_rank)
        device = torch.device("npu", visible_rank)

        try:
            # vLLM helpers can have their own torch.compile decorators. Keep
            # them eager for this worker's lifetime, including model loading.
            # ExitStack restores the caller's stance even on startup failure.
            self._resources.enter_context(torch.compiler.set_stance("force_eager"))
            self.current_platform.set_device(device)
            self.device = device
            self._resources.callback(torch.npu.empty_cache)
            self._resources.callback(gc.collect)
            check_device()

            # Register cleanup before the native calls, which may allocate a
            # subset of the groups before raising.
            self._resources.callback(destroy_distributed_environment)
            self._resources.callback(destroy_model_parallel)
            with set_current_vllm_config(self.vllm_config):
                init_distributed_environment(
                    world_size=1,
                    rank=self.rank,
                    distributed_init_method=self.distributed_init_method,
                    local_rank=self.local_rank,
                    backend="hccl",
                )
                if torch.distributed.get_backend() != "hccl":
                    raise RuntimeError("Ascend distributed initialization did not select HCCL")
                ensure_model_parallel_initialized(1, 1, 1, 1, backend="hccl")
                set_random_seed(self.model_config.seed)

                # Account for communication allocations before budgeting KV
                # memory; profiling and the physical KV layout belong to V2.
                gc.collect()
                torch.npu.empty_cache()
                self.init_snapshot = npu_memory_snapshot(device)
                self.requested_memory = request_memory(self.init_snapshot, self.cache_config)

                self._resources.callback(reset_workspace_manager)
                init_workspace_manager(device, num_ubatches=1)
                self._resources.callback(self._close_runner)
                self.model_runner = self._make_model_runner()
        except BaseException:
            self._cleanup_failed_startup()
            raise

    def _cleanup_failed_startup(self) -> None:
        try:
            self.shutdown()
        except Exception:
            logger.exception("Failed to clean up partial Ascend Worker initialization")

    def _require_runner(self) -> AscendModelRunner:
        if self.model_runner is None:
            raise RuntimeError("The Ascend Worker is not initialized")
        return self.model_runner

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        runner = self._require_runner()
        try:
            with set_current_vllm_config(self.vllm_config):
                runner.load_model(load_dummy_weights=load_dummy_weights)
        except BaseException:
            self._cleanup_failed_startup()
            raise

    def reload_weights(
        self,
        weights_iterator: Iterable[tuple[str, torch.Tensor]] | None = None,
        weights_path: str | None = None,
        is_checkpoint_format: bool = True,
    ) -> None:
        runner = self._require_runner()
        with set_current_vllm_config(self.vllm_config):
            runner.reload_weights(weights_iterator, weights_path, is_checkpoint_format)

    def get_model(self) -> Module:
        return self._require_runner().get_model()

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        """Expose the generation task to the native vLLM EngineCore frontend."""
        return ("generate",)

    def synchronize_device(self) -> None:
        if self.device is not None:
            torch.npu.synchronize(self.device)

    def get_kv_cache_layer_configs(self) -> dict[str, KVCacheLayerConfig]:
        return self._require_runner().get_kv_cache_layer_configs()

    def _apply_kv_plan(self, runner: AscendModelRunner, suffix: int) -> None:
        """An integration can look up a persisted KV budget before profiling."""

    def _check_runtime(self) -> None:
        check_runtime()

    def determine_available_memory(self) -> int:
        runner = self._require_runner()
        assert self.device is not None
        if self._kv_budget is not None:
            return self._kv_budget
        suffix = runner.beam_execution.suffix_memory_bytes() if runner.beam_execution else 0
        original = self.cache_config.kv_cache_memory_bytes
        try:
            if original is None:
                self._apply_kv_plan(runner, suffix)
            self._kv_budget = self._measure_kv_budget(runner, suffix)
        except BaseException:
            self.cache_config.kv_cache_memory_bytes = original
            self._save_kv_plan = False
            raise
        return self._kv_budget

    def _measure_kv_budget(self, runner: AscendModelRunner, suffix: int) -> int:
        # Explicit KV and a cache hit both give the final scheduler budget.
        # Warm the model without charging the graph plan twice.
        if self.cache_config.kv_cache_memory_bytes is not None:
            runner.profile_run()
            gc.collect()
            torch.npu.empty_cache()
            return self.cache_config.kv_cache_memory_bytes
        non_kv_memory = profile_non_kv_memory(self.init_snapshot, self.device, runner.profile_run)
        available = self.requested_memory - non_kv_memory - suffix - runner.graph_reserved_bytes()
        if available <= 0:
            raise RuntimeError("Insufficient NPU memory for KV Cache after model profiling")
        return int(available)

    def initialize_from_config(self, config: KVCacheConfig) -> None:
        from vllm.v1.attention.backends.utils import record_kv_cache_layout

        self.cache_config.num_gpu_blocks = config.num_blocks
        if config.kv_cache_layout is not None:
            record_kv_cache_layout(self.cache_config, config.kv_cache_layout)
        self.cache_config.hash_block_size = config.hash_block_size
        self.cache_config.cache_hit_alignment_tokens = config.cache_hit_alignment_tokens
        self._require_runner().initialize_kv_cache(config)

    def compile_or_warm_up_model(self) -> CompilationTimes:
        from vllm.v1.worker.worker_base import CompilationTimes

        # Memory profiling already warmed the model before persistent KV allocation.
        self._require_runner().capture_startup_graphs()
        if self._save_kv_plan and self._kv_budget is not None:
            from vllm.v1.worker.startup_plan import maybe_save_startup_plan

            maybe_save_startup_plan(self, self._kv_budget)
            self._save_kv_plan = False
        return CompilationTimes(
            language_model=self.vllm_config.compilation_config.compilation_time,
            encoder=0.0,
        )

    def execute_model(self, scheduler_output, intermediate_tensors=None):
        return self._require_runner().execute_model(scheduler_output, intermediate_tensors)

    def sample_tokens(self, grammar_output=None):
        return self._require_runner().sample_tokens(grammar_output)

    def shutdown(self) -> None:
        try:
            self._resources.close()
        finally:
            self.device = None
            self._kv_budget = None
            self._save_kv_plan = False
