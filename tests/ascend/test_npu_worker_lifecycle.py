# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Native NPU lifecycle test; does not run model forward or access a model hub."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.l2, pytest.mark.npu_test]


def test_triton_torch_launcher_cold_build(tmp_path: Path) -> None:
    """Exercise the installed overlay with a fresh driver cache and default compiler."""
    cache = tmp_path / "triton"
    env = dict(os.environ, TRITON_CACHE_DIR=str(cache))
    env.pop("CC", None)
    env.pop("CXX", None)
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import torch_npu; from triton.backends.ascend.driver import NPUUtils; "
            "NPUUtils().get_so_path()",
        ],
        env=env,
        check=True,
    )
    assert any(path.stat().st_size for path in cache.rglob("npu_utils.so"))


def test_native_worker_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_PLUGINS", "vllm_gr_ascend")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    pytest.importorskip("torch_npu")
    import torch

    if not torch.npu.is_available():
        pytest.skip("No usable Ascend NPU")

    from transformers import Qwen3Config
    from vllm.config import (
        CacheConfig,
        DeviceConfig,
        LoadConfig,
        ModelConfig,
        SchedulerConfig,
        VllmConfig,
    )
    from vllm.platforms import current_platform
    from vllm.utils.network_utils import get_distributed_init_method, get_open_port
    from vllm.v1.worker.workspace import is_workspace_manager_initialized

    from vllm_ascend_native.platform import AscendPlatform
    from vllm_ascend_native.worker.worker import AscendWorker

    assert isinstance(current_platform, AscendPlatform)
    Qwen3Config(
        architectures=["Qwen3ForCausalLM"],
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=128,
        max_position_embeddings=64,
    ).save_pretrained(tmp_path)
    config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path),
            skip_tokenizer_init=True,
            dtype="float16",
            enforce_eager=True,
            max_model_len=64,
        ),
        device_config=DeviceConfig(),
        cache_config=CacheConfig(gpu_memory_utilization=0.1),
        load_config=LoadConfig(load_format="dummy"),
        scheduler_config=SchedulerConfig(
            max_model_len=64,
            is_encoder_decoder=False,
            max_num_batched_tokens=64,
            max_num_seqs=1,
            enable_chunked_prefill=False,
        ),
    )
    assert config.parallel_config.worker_cls == "vllm_ascend_native.worker.worker.AscendWorker"
    worker = AscendWorker(
        config,
        local_rank=0,
        rank=0,
        distributed_init_method=get_distributed_init_method("127.0.0.1", get_open_port()),
        is_driver_worker=True,
    )

    # Model-independent helpers may already be decorated before startup.
    def probe(x: torch.Tensor) -> torch.Tensor:
        return x + int(torch.compiler.is_compiling())

    decorated = torch.compile(probe, backend="eager")
    try:
        worker.init_device()
        assert decorated(torch.zeros(1, device=worker.device)).item() == 0
        assert worker.device.type == "npu"
        assert torch.distributed.get_backend() == "hccl"
        assert torch.distributed.get_world_size() == 1
        assert is_workspace_manager_initialized()
        assert worker.requested_memory > 0
        with pytest.raises(RuntimeError, match="already initialized"):
            worker.init_device()
        worker.load_model()
        layers = worker.get_kv_cache_layer_configs()
        assert len(layers) == 1
        layer = next(iter(layers.values()))
        assert layer.spec.block_size == 128
        assert layer.spec.page_size_bytes == 2 * 128 * 2 * 128 * 2
    finally:
        worker.shutdown()
    with pytest.raises(RuntimeError, match="not initialized"):
        worker.get_kv_cache_layer_configs()
    assert not torch.distributed.is_initialized()
    assert not is_workspace_manager_initialized()
