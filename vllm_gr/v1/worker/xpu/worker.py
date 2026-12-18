# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""XPU GR Worker using native device and workspace initialization."""

from vllm.v1.worker.xpu_worker import XPUWorker

from vllm_gr.v1.engine.worker_readiness import worker_backend_readiness
from vllm_gr.v1.worker.gr_context import get_beam_graph_runtime_stats
from vllm_gr.v1.worker.gr_gc import freeze_gc_after_warmup
from vllm_gr.v1.worker.hot_update import reload_trie


class XPUGRWorker(XPUWorker):
    get_gr_worker_readiness = worker_backend_readiness
    get_gr_beam_graph_runtime_stats = get_beam_graph_runtime_stats
    gr_freeze_gc_after_warmup = freeze_gc_after_warmup
    reload_trie = reload_trie

    def __init__(self, *args, **kwargs):
        from vllm_gr.platforms import install_gr_platform_on_worker

        super().__init__(*args, **kwargs)
        install_gr_platform_on_worker(self.vllm_config)

    def _make_model_runner(self):
        if self.vllm_config.is_mm_encoder_only:
            return super()._make_model_runner()
        if self.device is None:
            raise RuntimeError("The native XPU Worker must initialize the device before the runner")
        from .runner import XPUGRModelRunnerV2

        return XPUGRModelRunnerV2(self.vllm_config, self.device)
