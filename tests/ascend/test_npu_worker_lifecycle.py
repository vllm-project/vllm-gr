# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Native NPU lifecycle test; does not run model forward or access a model hub."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import Mock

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


@pytest.mark.parametrize("store", [False, True])  # type: ignore[misc]
def test_native_worker_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: bool
) -> None:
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
        KVTransferConfig,
        LoadConfig,
        ModelConfig,
        SchedulerConfig,
        VllmConfig,
    )
    from vllm.distributed.kv_transfer import has_kv_transfer_group
    from vllm.platforms import current_platform
    from vllm.utils.network_utils import get_distributed_init_method, get_open_port
    from vllm.v1.worker.workspace import is_workspace_manager_initialized

    from vllm_gr.platforms.npu.platform import AscendPlatform
    from vllm_gr.platforms.npu.worker import AscendWorker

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
    transfer = None
    if store:
        transfer = KVTransferConfig(
            kv_connector="UserStoreConnector",
            kv_connector_module_path="vllm_gr.v1.distributed.kv_transfer.user_store.connector",
            kv_role="kv_both",
            kv_load_failure_policy="recompute",
            kv_connector_extra_config={"store_backend": "local_host"},
        )
    config = VllmConfig(
        kv_transfer_config=transfer,
        model_config=ModelConfig(
            model=str(tmp_path),
            skip_tokenizer_init=True,
            dtype="float16",
            enforce_eager=not store,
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
            disable_hybrid_kv_cache_manager=True if store else None,
        ),
    )
    assert config.parallel_config.worker_cls == "vllm_gr.platforms.npu.worker.AscendWorker"
    worker = AscendWorker(
        config,
        local_rank=0,
        rank=0,
        distributed_init_method=get_distributed_init_method("127.0.0.1", get_open_port()),
        is_driver_worker=True,
    )
    try:
        worker.init_device()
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
        if store:
            _exercise_user_store(worker, layers)
    finally:
        worker.shutdown()
    with pytest.raises(RuntimeError, match="not initialized"):
        worker.get_kv_cache_layer_configs()
    assert not torch.distributed.is_initialized()
    assert not is_workspace_manager_initialized()
    assert not has_kv_transfer_group()


def _exercise_user_store(worker: Any, layers: dict[str, Any]) -> None:
    """Drive the real V1 wrapper and NPU pages without a model forward."""
    import torch
    from vllm.v1.attention.backends.utils import resolve_kv_cache_layout
    from vllm.v1.core import kv_cache_planning as planning
    from vllm.v1.core.sched.output import SchedulerOutput

    from vllm_gr.v1.distributed.kv_transfer.user_store import protocol, scheduler

    config = worker.vllm_config
    supported = worker.get_supported_kv_cache_layouts()
    layout = resolve_kv_cache_layout(config, [supported], layers.values())
    worker.set_kv_cache_layout(layout.name, config.parallel_config.cp_kv_cache_interleave_size)
    groups = planning.get_kv_cache_groups(config, layers)
    plan = planning.get_kv_cache_config_from_groups(config, groups, num_blocks=3)
    worker.initialize_from_config(plan)
    assert worker.get_kv_connector_handshake_metadata() is None
    runner = worker.model_runner
    runner._weights_valid = runner._gr_ready = True
    runner.beam_execution = Mock()
    (pages,) = runner.kv_cache.caches.values()
    pages[:, 1].fill_(7)
    key = protocol.SnapshotKey("ns", "salt", "uid", "v1", 128, "a" * 64)
    save = protocol.SnapshotSavePlan("r", "s", key, "g", 128, 128, (1,))
    frame = SchedulerOutput.make_empty()
    frame.kv_connector_metadata = scheduler.UserStoreMetadata(saves=(save,))
    saved = worker.execute_model(frame).kv_connector_output.kv_connector_worker_meta.receipts[0]
    assert saved.success and saved.manifest
    frame.new_block_ids_to_zero = [2]
    load = protocol.SnapshotLoadPlan("r", "l", saved.manifest, (2,))
    frame.kv_connector_metadata = scheduler.UserStoreMetadata(loads=(load,))
    loaded = worker.execute_model(frame).kv_connector_output.kv_connector_worker_meta.receipts[0]
    assert loaded.success and torch.equal(pages[:, 2], pages[:, 1])
