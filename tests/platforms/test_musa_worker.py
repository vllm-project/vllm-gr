# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check MUSA worker routing without importing the accelerator runtime."""

import subprocess
import sys

import pytest

from tests.helpers.paths import REPO_ROOT

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_musa_worker_uses_the_vendor_lifecycle_and_runner_factory() -> None:
    code = """
import importlib
import sys
from types import ModuleType
from unittest.mock import patch

events = []

class NativeWorker:
    def __init__(self, use_v2):
        self.vllm_config = object()
        self.device = object()
        self.use_v2_model_runner = use_v2

    def init_device(self):
        events.append("vendor device/workspace")
        self.model_runner = self._make_model_runner()
        events.append("vendor architecture check")

    def _make_model_runner(self):
        events.append("vendor V2")
        return object()

class GRV1Runner:
    def __init__(self, config, device):
        events.append("GR V1")
        self.config = config
        self.device = device

for name, attributes in (
    ("vllm_musa.worker", {"MTGPUWorker": NativeWorker}),
    ("vllm_gr.v1.worker.cuda.v1.model_runner", {"CudaGRModelRunnerV1": GRV1Runner}),
    ("vllm_gr.v1.engine.worker_readiness", {"worker_backend_readiness": None}),
    ("vllm_gr.v1.worker.gr_context", {"get_beam_graph_runtime_stats": None}),
    ("vllm_gr.v1.worker.gr_gc", {"freeze_gc_after_warmup": None}),
    ("vllm_gr.v1.worker.hot_update", {"reload_trie": None}),
):
    module = ModuleType(name)
    vars(module).update(attributes)
    sys.modules[name] = module

with patch("vllm_gr.platforms.install_gr_platform_on_worker") as install:
    worker_cls = importlib.import_module("vllm_gr.v1.worker.musa.worker").MUSAGRWorker
    worker = worker_cls(False)
    install.assert_called_once_with(worker.vllm_config)
    assert worker_cls.init_device is NativeWorker.init_device
    worker.init_device()
    assert events == ["vendor device/workspace", "GR V1", "vendor architecture check"]
    assert worker.model_runner.config is worker.vllm_config
    assert worker.model_runner.device is worker.device

    events.clear()
    worker_cls(True).init_device()
    assert events == ["vendor device/workspace", "vendor V2", "vendor architecture check"]
assert "vllm_gr.v1.worker.cuda.worker" not in sys.modules
assert "vllm_gr.v1.worker.cuda.v2.model_runner" not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, check=True, capture_output=True, text=True
    )
