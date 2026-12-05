# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""MLU Worker integration through the native V2 Runner factory."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_mlu.v1.worker.gpu_worker import MLUWorker

from vllm_gr.platforms import get_current_gr_platform, install_gr_platform_on_worker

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

    def reload_trie(self, path: str, version: str) -> dict:
        raise ValueError("MLU GR requires an engine restart to load a new catalog")
