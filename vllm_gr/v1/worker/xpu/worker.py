# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm (v0.30.0 XPUWorker.init_device).
"""Single-device XPU GR Worker with native initialization services."""

import gc
import os

import torch
from vllm.platforms import current_platform
from vllm.utils.mem_utils import MemorySnapshot
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.utils import report_usage_stats
from vllm.v1.worker.gpu_worker import init_worker_distributed_environment
from vllm.v1.worker.utils import request_memory
from vllm.v1.worker.workspace import init_workspace_manager
from vllm.v1.worker.xpu_worker import XPUWorker

from vllm_gr.v1.worker.gr_context import get_beam_graph_runtime_stats
from vllm_gr.v1.worker.gr_gc import freeze_gc_after_warmup
from vllm_gr.v1.worker.hot_update import reload_trie


class XPUGRWorker(XPUWorker):
    get_gr_beam_graph_runtime_stats = get_beam_graph_runtime_stats
    gr_freeze_gc_after_warmup = freeze_gc_after_warmup
    reload_trie = reload_trie

    def init_device(self):
        parallel = self.parallel_config
        if (
            parallel.world_size != 1
            or parallel.data_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
            or self.local_rank != 0
        ):
            raise ValueError("XPU GR Worker requires single-device execution")
        if not self.use_v2_model_runner:
            raise ValueError("XPU GR Worker requires VLLM_USE_V2_MODEL_RUNNER=1")
        self.device = torch.device("xpu:0")
        torch.accelerator.set_device_index(self.device)
        current_platform.check_if_supports_dtype(self.model_config.dtype)
        torch.accelerator.empty_cache()
        self.init_gpu_memory = torch.xpu.get_device_properties(0).total_memory
        os.environ.setdefault("CCL_ATL_TRANSPORT", "ofi")
        os.environ["LOCAL_WORLD_SIZE"] = "1"
        os.environ["LOCAL_RANK"] = "0"
        init_worker_distributed_environment(
            self.vllm_config,
            self.rank,
            self.distributed_init_method,
            self.local_rank,
            current_platform.dist_backend,
        )
        set_random_seed(self.model_config.seed)
        gc.collect()
        torch.accelerator.empty_cache()
        self.init_snapshot = MemorySnapshot(device=self.device)
        self.requested_memory = request_memory(self.init_snapshot, self.cache_config)
        init_workspace_manager(self.device, 1)

        from .runner import XPUGRModelRunnerV2

        self.model_runner = XPUGRModelRunnerV2(self.vllm_config, self.device)
        if self.rank == 0:
            report_usage_stats(self.vllm_config)
