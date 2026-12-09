# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from vllm_musa.worker import MTGPUWorker

from vllm_gr.v1.engine.worker_readiness import worker_backend_readiness
from vllm_gr.v1.worker.gr_context import get_beam_graph_runtime_stats
from vllm_gr.v1.worker.gr_gc import freeze_gc_after_warmup
from vllm_gr.v1.worker.hot_update import reload_trie


class MUSAGRWorker(MTGPUWorker):
    """Select the GR model runner through the vLLM-MUSA worker."""

    get_gr_worker_readiness = worker_backend_readiness
    get_gr_beam_graph_runtime_stats = get_beam_graph_runtime_stats
    gr_freeze_gc_after_warmup = freeze_gc_after_warmup
    reload_trie = reload_trie

    def __init__(self, *args, **kwargs):
        from vllm_gr.platforms import install_gr_platform_on_worker

        super().__init__(*args, **kwargs)
        install_gr_platform_on_worker(self.vllm_config)

    def _make_model_runner(self):
        # MUSA still uses the 0.32 runtime and owns its native V2 runner.
        if self.use_v2_model_runner:
            return super()._make_model_runner()

        from ..cuda.v1.model_runner import CudaGRModelRunnerV1

        return CudaGRModelRunnerV1(self.vllm_config, self.device)
