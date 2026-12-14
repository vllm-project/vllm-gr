# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Startup boundary for the opt-in Ascend V2 UserStoreConnector."""

from types import SimpleNamespace

import pytest

from vllm_gr.config.execution import validate_gr_execution_runtime
from vllm_gr.config.models import GRConfig, UserKVConfig
from vllm_gr.v1.distributed.kv_transfer.user_store.backends.mooncake_store import (
    MooncakeSnapshotStore,
)
from vllm_gr.v1.distributed.kv_transfer.user_store.connector import UserStoreConnector

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.fixture  # type: ignore[misc]
def runtime() -> SimpleNamespace:
    return SimpleNamespace(
        _vllm_gr_parsed_config=GRConfig(
            user_kv=UserKVConfig(enabled=True, namespace="test", max_users=1, max_blocks=1)
        ),
        device_config=SimpleNamespace(device_type="npu"),
        model_config=SimpleNamespace(enable_sleep_mode=False),
        scheduler_config=SimpleNamespace(
            async_scheduling=True, disable_hybrid_kv_cache_manager=True
        ),
        kv_transfer_config=SimpleNamespace(
            kv_connector="UserStoreConnector",
            kv_connector_module_path="vllm_gr.v1.distributed.kv_transfer.user_store.connector",
            kv_role="kv_both",
            kv_load_failure_policy="recompute",
            kv_connector_extra_config={"store_backend": "local_host"},
        ),
    )


@pytest.mark.parametrize("device_type", ["npu", "cuda"])  # type: ignore[misc]
@pytest.mark.parametrize("store_backend", ["local_host", "mooncake_store"])  # type: ignore[misc]
def test_admits_configured_v2_store(
    runtime: SimpleNamespace, store_backend: str, device_type: str
) -> None:
    runtime.device_config.device_type = device_type
    runtime.kv_transfer_config.kv_connector_extra_config["store_backend"] = store_backend
    validate_gr_execution_runtime(runtime)


@pytest.mark.parametrize(  # type: ignore[misc]
    ("section", "name", "invalid", "message"),
    [
        (None, "_vllm_gr_parsed_config", GRConfig(), "requires gr.user_kv.enabled"),
        ("device_config", "device_type", "cpu", "requires CUDA or Ascend ModelRunner V2"),
        ("model_config", "enable_sleep_mode", True, "does not support sleep mode"),
        ("scheduler_config", "disable_hybrid_kv_cache_manager", False, "disable_hybrid"),
        ("kv_transfer_config", "kv_connector", "OtherConnector", "does not support kv_transfer"),
        ("kv_transfer_config", "kv_connector_module_path", "wrong", "connector module path"),
        ("kv_transfer_config", "kv_load_failure_policy", "fail", "load_failure_policy"),
        (
            "kv_transfer_config",
            "kv_connector_extra_config",
            None,
            "store_backend must be local_host or mooncake_store",
        ),
    ],
)
def test_rejects_unsupported_user_store_runtime(
    runtime: SimpleNamespace, section: str | None, name: str, invalid: object, message: str
) -> None:
    owner = runtime if section is None else getattr(runtime, section)
    setattr(owner, name, invalid)
    with pytest.raises(ValueError, match=message):
        validate_gr_execution_runtime(runtime)


def test_cuda_platform_routes_user_store_startup_and_transfer(runtime: SimpleNamespace) -> None:
    import torch
    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec

    from tests.helpers.rocm_platform import RocmGRPlatform
    from vllm_gr.platforms.cuda.platform import CudaGRPlatform
    from vllm_gr.platforms.interface import UnspecifiedGRPlatform
    from vllm_gr.v1.worker.cuda.user_store_transfer import CudaUserStoreTransfer

    platform = object.__new__(CudaGRPlatform)
    with pytest.raises(ValueError, match="requires CUDA ModelRunner V2"):
        platform.validate_user_store_startup(runtime)
    runtime.device_config.device_type = "cuda"
    platform.validate_user_store_startup(runtime)
    runtime.weight_transfer_config = SimpleNamespace(backend="nccl")
    with pytest.raises(ValueError, match="weight_transfer_config"):
        platform.validate_user_store_startup(runtime)
    runtime.weight_transfer_config = None
    with pytest.raises(ValueError, match="not supported on this platform"):
        UnspecifiedGRPlatform().validate_user_store_startup(runtime)
    with pytest.raises(ValueError, match="not supported on this platform"):
        object.__new__(RocmGRPlatform).validate_user_store_startup(runtime)

    def config(block_size: int) -> KVCacheConfig:
        spec = FullAttentionSpec(
            block_size=block_size, num_kv_heads=2, head_size=8, dtype=torch.float16
        )
        return KVCacheConfig(
            num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[KVCacheGroupSpec(["l"], spec)]
        )

    assert isinstance(platform.create_user_store_transfer(config(16)), CudaUserStoreTransfer)
    with pytest.raises(ValueError, match="multiple of 16"):
        platform.create_user_store_transfer(config(8))


def test_cuda_v2_rejects_weight_reload_with_user_store(runtime: SimpleNamespace) -> None:
    from unittest.mock import Mock

    import torch

    from vllm_gr.v1.worker.cuda.v2.model_runner import CudaGRModelRunnerV2
    from vllm_gr.v1.worker.cuda.worker import CudaGRWorker

    runtime.device_config.device_type = "cuda"
    runner = object.__new__(CudaGRModelRunnerV2)
    runner.vllm_config = runtime
    with pytest.raises(ValueError, match="requires an engine restart"):
        runner.reload_weights()

    model = torch.nn.Linear(2, 2, bias=False)
    torch.nn.init.ones_(model.weight)
    worker = object.__new__(CudaGRWorker)
    worker.vllm_config = runtime
    worker.model_runner = SimpleNamespace(get_model=lambda: model)
    worker.weight_transfer_engine = Mock()
    worker._weight_update_active = False
    for is_draft in (False, True):
        with pytest.raises(ValueError, match="requires an engine restart"):
            worker._start_weight_update(is_draft=is_draft)
    worker.weight_transfer_engine.start_weight_update.assert_not_called()
    assert not worker._weight_update_active

    with pytest.raises(ValueError, match="requires an engine restart"):
        worker.reset_weights()
    assert torch.equal(model.weight, torch.ones(2, 2))


def test_connector_disables_native_sleep_mode(runtime: SimpleNamespace) -> None:
    assert not UserStoreConnector.supports_sleep_mode(runtime.kv_transfer_config)


def test_mooncake_missing_config_names_supported_options(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MOONCAKE_CONFIG_PATH", raising=False)
    with pytest.raises(
        ValueError, match="^Set config_path or MOONCAKE_CONFIG_PATH for mooncake_store$"
    ):
        MooncakeSnapshotStore()
