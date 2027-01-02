# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""MLU Worker integration through the native V2 Runner factory."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_mlu.v1.worker.gpu_worker import MLUWorker

from vllm_gr.config import GRConfig
from vllm_gr.logger import init_logger
from vllm_gr.platforms import get_current_gr_platform, install_gr_platform_on_worker

logger = init_logger(__name__)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from .model_runner import MLUGRModelRunner


class MLUGRWorker(MLUWorker):
    """Reuse vendor device setup, workspace, model loading and shutdown."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        local_rank: int,
        rank: int,
        distributed_init_method: str,
        is_driver_worker: bool = False,
    ) -> None:
        from vllm_gr.platforms.mlu.config_patch import apply_mlu_config_patch

        apply_mlu_config_patch()
        get_current_gr_platform().check_and_update_gr_config(vllm_config)
        super().__init__(
            vllm_config=vllm_config,
            local_rank=local_rank,
            rank=rank,
            distributed_init_method=distributed_init_method,
            is_driver_worker=is_driver_worker,
        )
        install_gr_platform_on_worker(self.vllm_config)

    def _make_model_runner(self) -> MLUGRModelRunner:
        from vllm_mlu._mlu_utils import VLLM_MLU_DP_AR_OVERLAP

        from .model_runner import MLUGRModelRunner

        if self.vllm_config.is_mm_encoder_only or VLLM_MLU_DP_AR_OVERLAP:
            raise ValueError("MLUGRWorker requires the native decoder Runner without DP overlap")
        return MLUGRModelRunner(self.vllm_config, self.device)

    def determine_available_memory(self) -> int:
        available = super().determine_available_memory()
        gr = GRConfig.from_vllm_config(self.vllm_config)
        width = gr.beam_max_width
        if width is None or self.cache_config.kv_cache_memory_bytes:
            return available

        from vllm_gr.platforms.mlu.config import MLUOptions
        from vllm_gr.v1.attention.backends.beam_attn_mlu import (
            MLUBeamKVPool,
            MLUPagedBeamKVPool,
        )

        specs = self.get_kv_cache_spec()
        if MLUOptions.from_gr_config(gr).paged_decode:
            mode = "paged"
            workspace = MLUPagedBeamKVPool.estimate_device_bytes(
                specs, width, self.model_config.max_model_len
            )
        else:
            mode = "split"
            workspace = MLUBeamKVPool.estimate_device_bytes(
                len(specs),
                width,
                self.model_config.get_num_kv_heads(self.vllm_config.parallel_config),
                self.model_config.get_head_size(),
                self.model_config.dtype,
                block_size=next(iter(specs.values())).block_size,
                max_prompt_length=self.model_config.max_model_len,
            )
        available -= workspace
        if available <= 0:
            raise ValueError(
                f"MLU {mode} Beam workspace requires {workspace} bytes within the KV memory budget"
            )
        # The pinned vendor profiler publishes total KV and non-KV bytes here.
        # block_memory and peak_memory are the values returned by get_memory_usage().
        self.available_kv_cache_memory_bytes -= workspace
        self.block_memory -= workspace
        self.peak_memory += workspace
        # Native vLLM uses this value for its persisted KV startup plan.
        self.peak_activation_memory += workspace
        logger.info("Reserved %d bytes from native KV memory for %s Beam Decode", workspace, mode)
        return available

    def reload_trie(self, path: str, version: str) -> dict:
        raise ValueError("MLU GR requires an engine restart to load a new catalog")
