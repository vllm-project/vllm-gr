# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host tests with explicit vLLM 0.34 and TorchNPU contract doubles."""

import importlib
import sys
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


@dataclass
class LoadConfig:
    load_format: str = "auto"
    device: str | None = None


@pytest.fixture
def native(monkeypatch):
    events = []
    state = SimpleNamespace(distributed=False, workspace=False)

    def module(name, **attrs):
        result = ModuleType(name)
        result.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, result)
        return result

    def event(name, **changes):
        def invoke(*args, **kwargs):
            events.append(name)
            for key, value in changes.items():
                setattr(state, key, value)

        return Mock(side_effect=invoke)

    npu = SimpleNamespace(
        device_count=Mock(return_value=1),
        is_available=Mock(return_value=True),
        is_initialized=Mock(return_value=False),
        get_soc_version=Mock(return_value=220),
        get_device_name=Mock(return_value="Ascend910B"),
        get_device_properties=Mock(
            return_value=SimpleNamespace(uuid="device-0", total_memory=1024)
        ),
        set_device=event("set_device"),
        manual_seed_all=Mock(),
        empty_cache=event("empty_cache"),
        synchronize=Mock(),
        reset_peak_memory_stats=Mock(),
        max_memory_allocated=Mock(return_value=128),
        memory_stats=Mock(
            return_value={
                "allocated_bytes.all.peak": 128,
                "allocated_bytes.all.current": 64,
            }
        ),
        mem_get_info=Mock(return_value=(1024, 2048)),
        memory_reserved=Mock(return_value=256),
    )

    class Device(tuple):
        def __new__(cls, kind, index=None):
            return super().__new__(cls, (kind, index))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

    @contextmanager
    def inference_mode():
        yield

    torch = module(
        "torch",
        inference_mode=inference_mode,
        __version__="2.10.0+vendor",
        npu=npu,
        float16="fp16",
        bfloat16="bf16",
        float32="fp32",
        device=Device,
        distributed=SimpleNamespace(
            is_initialized=lambda: state.distributed,
            is_backend_available=Mock(return_value=True),
            get_backend=Mock(return_value="hccl"),
        ),
    )
    torch_npu = module("torch_npu", __version__="2.10.0.post7")
    cann = module("torch_npu.utils", get_cann_version=Mock(return_value="9.3.0"))
    vllm = module("vllm", __version__="0.34.0+empty")

    @contextmanager
    def current_config(config):
        events.append("config_enter")
        try:
            yield
        finally:
            events.append("config_exit")

    module(
        "vllm.config",
        CompilationMode=SimpleNamespace(NONE="none", VLLM_COMPILE="vllm_compile"),
        CUDAGraphMode=SimpleNamespace(NONE="none"),
        set_current_vllm_config=current_config,
    )

    class Platform:
        @classmethod
        def logical_device_id_to_visible_device_id(cls, local_rank):
            return local_rank

    module(
        "vllm.platforms.interface",
        Platform=Platform,
        PlatformEnum=SimpleNamespace(OOT="OOT"),
        set_assigned_physical_gpu_ids=Mock(),
    )
    distributed = module(
        "vllm.distributed",
        init_distributed_environment=event("distributed", distributed=True),
        ensure_model_parallel_initialized=event("model_parallel"),
        destroy_model_parallel=event("destroy_model_parallel"),
        destroy_distributed_environment=event("destroy_distributed", distributed=False),
    )
    snapshot = SimpleNamespace()

    @contextmanager
    def device_memory_profiler(device):
        yield SimpleNamespace(consumed_memory=128)

    memory = module(
        "vllm.utils.mem_utils",
        MemorySnapshot=Mock(return_value=snapshot),
        DeviceMemoryProfiler=device_memory_profiler,
    )
    seed = module(
        "vllm.utils.torch_utils",
        set_random_seed=event("seed"),
        set_default_torch_dtype=lambda dtype: nullcontext(),
    )
    utils = module("vllm.v1.worker.utils", request_memory=Mock(return_value=512))
    workspace = module(
        "vllm.v1.worker.workspace",
        init_workspace_manager=event("workspace", workspace=True),
        is_workspace_manager_initialized=lambda: state.workspace,
        reset_workspace_manager=event("reset_workspace", workspace=False),
    )
    model = Mock()
    model.eval.return_value = model
    native_loader = SimpleNamespace(create_model=Mock(return_value=model), load_weights=Mock())
    loader = module(
        "vllm.model_executor.model_loader", get_model_loader=Mock(return_value=native_loader)
    )
    postprocess = module(
        "vllm.model_executor.model_loader.utils", process_weights_after_loading=Mock()
    )

    class WorkerBase:
        def __init__(self, config, local_rank, rank, init_method, is_driver_worker):
            from vllm_gr_ascend.platform import AscendPlatform

            self.vllm_config = config
            self.parallel_config = config.parallel_config
            self.model_config = config.model_config
            self.cache_config = config.cache_config
            self.local_rank = local_rank
            self.rank = rank
            self.distributed_init_method = init_method
            self.current_platform = AscendPlatform()
            self.device = None

    module("vllm.v1.worker.worker_base", WorkerBase=WorkerBase)
    for name in (
        "platform",
        "runtime",
        "model_runner",
        "worker",
        "input_batch",
        "kv_cache",
        "attention",
        "memory",
    ):
        monkeypatch.delitem(sys.modules, f"vllm_gr_ascend.{name}", raising=False)
    platform = importlib.import_module("vllm_gr_ascend.platform")
    runtime = importlib.import_module("vllm_gr_ascend.runtime")
    worker = importlib.import_module("vllm_gr_ascend.worker")
    config = SimpleNamespace(
        additional_config={},
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_expert_parallel=False,
            worker_cls="auto",
            assigned_physical_gpu_ids=None,
        ),
        compilation_config=SimpleNamespace(mode=None, cudagraph_mode=None),
        model_config=SimpleNamespace(
            seed=123,
            hf_config=SimpleNamespace(model_type="qwen3"),
            dtype=torch.bfloat16,
            quantization=None,
        ),
        cache_config=SimpleNamespace(block_size=None, user_specified_block_size=False),
        scheduler_config=SimpleNamespace(enable_chunked_prefill=False),
        load_config=LoadConfig(),
    )
    yield SimpleNamespace(
        torch=torch,
        torch_npu=torch_npu,
        cann=cann,
        vllm=vllm,
        npu=npu,
        platform=platform.AscendPlatform,
        runtime=runtime,
        worker=worker.AscendWorker,
        config=config,
        distributed=distributed,
        memory=memory,
        utils=utils,
        workspace=workspace,
        loader=loader,
        native_loader=native_loader,
        postprocess=postprocess,
        seed=seed,
        snapshot=snapshot,
        model=model,
        events=events,
        state=state,
    )
    for name in (
        "platform",
        "runtime",
        "model_runner",
        "worker",
        "input_batch",
        "kv_cache",
        "attention",
        "memory",
    ):
        sys.modules.pop(f"vllm_gr_ascend.{name}", None)


def test_registration_and_platform_operations(native, monkeypatch):
    from vllm_gr_ascend import register

    assert register() == "vllm_gr_ascend.platform.AscendPlatform"
    native.npu.device_count.return_value = 0
    assert register() is None
    monkeypatch.setitem(sys.modules, "torch_npu", None)
    assert register() is None
    native.npu.set_device.assert_not_called()
    platform = native.platform
    platform.import_kernels()
    from vllm_gr_ascend import ops

    layers = ModuleType("vllm_gr_ascend.ops.layers")
    monkeypatch.setitem(sys.modules, "vllm_gr_ascend.ops.layers", layers)
    monkeypatch.setattr(ops, "layers", layers, raising=False)
    platform.import_ir_kernels()
    assert (platform._enum, platform.device_type, platform.dispatch_key, platform.dist_backend) == (
        "OOT",
        "npu",
        "PrivateUse1",
        "hccl",
    )
    assert platform.get_device_name() == "Ascend910B"
    assert platform.get_device_uuid() == "device-0"
    with pytest.raises(NotImplementedError, match="initialized runtime"):
        platform.get_device_total_memory()
    native.npu.is_initialized.return_value = True
    assert platform.get_device_total_memory() == 1024
    assert platform.get_current_memory_usage() == 128
    platform.manual_seed_all(123)
    native.npu.manual_seed_all.assert_called_once_with(123)
    platform.check_if_supports_dtype(native.torch.float16)
    with pytest.raises(ValueError, match="FP16 and BF16"):
        platform.check_if_supports_dtype(native.torch.float32)


def test_platform_config(native):
    platform = native.platform
    platform.apply_config_platform_defaults(native.config)
    platform.check_and_update_config(native.config)
    assert native.config.parallel_config.worker_cls == "vllm_gr_ascend.worker.AscendWorker"
    native.config.parallel_config.worker_cls = "external.Worker"
    platform.check_and_update_config(native.config)
    assert native.config.parallel_config.worker_cls == "external.Worker"
    native.config.compilation_config.cudagraph_mode = "full"
    with pytest.raises(ValueError, match="native CUDA graphs"):
        platform.check_and_update_config(native.config)


@pytest.mark.parametrize(
    "field,value",
    [
        ("tensor_parallel_size", 2),
        ("pipeline_parallel_size", 2),
        ("data_parallel_size", 2),
        ("prefill_context_parallel_size", 2),
        ("decode_context_parallel_size", 2),
        ("enable_expert_parallel", True),
    ],
)
def test_unsupported_parallelism(native, field, value):
    native.platform.apply_config_platform_defaults(native.config)
    setattr(native.config.parallel_config, field, value)
    with pytest.raises(ValueError, match="single-rank"):
        native.platform.check_and_update_config(native.config)


@pytest.mark.parametrize(
    "package,version,message",
    [
        ("vllm", "0.30.0", "vLLM 0.34.0"),
        ("torch", "2.14.0", "Torch 2.10.0"),
        ("torch_npu", "2.10.0", "torch-npu 2.10.0.post7"),
    ],
)
def test_incompatible_versions(native, package, version, message):
    getattr(native, package).__version__ = version
    with pytest.raises(RuntimeError, match=message):
        native.runtime.check_runtime()


def test_runtime_checks_cann_npu_and_hccl(native):
    native.runtime.check_runtime()
    native.cann.get_cann_version.return_value = "8.5.1"
    with pytest.raises(RuntimeError, match="CANN 9.3.0"):
        native.runtime.check_runtime()
    native.cann.get_cann_version.return_value = "9.3.0"
    native.npu.is_available.return_value = False
    with pytest.raises(RuntimeError, match="No Ascend NPU"):
        native.runtime.check_runtime()
    native.npu.is_available.return_value = True
    native.torch.distributed.is_backend_available.return_value = False
    with pytest.raises(RuntimeError, match="HCCL"):
        native.runtime.check_runtime()


def make_worker(native, rank=0):
    return native.worker(native.config, 0, rank, "tcp://127.0.0.1:10001", True)


def test_worker_lifecycle_and_model_loading(native):
    worker = make_worker(native)
    worker.init_device()
    try:
        native.distributed.init_distributed_environment.assert_called_once_with(
            world_size=1,
            rank=0,
            distributed_init_method="tcp://127.0.0.1:10001",
            local_rank=0,
            backend="hccl",
        )
        native.distributed.ensure_model_parallel_initialized.assert_called_once_with(
            1,
            1,
            1,
            1,
            backend="hccl",
        )
        native.npu.set_device.assert_called_once_with(("npu", 0))
        native.seed.set_random_seed.assert_called_once_with(123)
        native.memory.MemorySnapshot.assert_called_once_with(device=("npu", 0), auto_measure=False)
        native.utils.request_memory.assert_called_once_with(
            native.snapshot, native.config.cache_config
        )
        native.workspace.init_workspace_manager.assert_called_once_with(("npu", 0), num_ubatches=1)
        assert native.events.index("model_parallel") < native.events.index("workspace")
        assert native.state.distributed and native.state.workspace
        assert worker.requested_memory == 512
        worker.load_model(load_dummy_weights=True)
        assert worker.get_model() is native.model
        native.native_loader.create_model.assert_called_once_with(
            vllm_config=native.config, model_config=native.config.model_config
        )
        native.native_loader.load_weights.assert_called_once_with(
            native.model, native.config.model_config
        )
        native.postprocess.process_weights_after_loading.assert_called_once_with(
            native.model, native.config.model_config, ("npu", 0)
        )
        assert native.loader.get_model_loader.call_args.args[0].load_format == "dummy"
        assert native.config.load_config.load_format == "auto"
        assert native.events[-4:] == ["config_enter", "empty_cache", "empty_cache", "config_exit"]
    finally:
        worker.shutdown()
    assert native.events[-4:] == [
        "reset_workspace",
        "destroy_model_parallel",
        "destroy_distributed",
        "empty_cache",
    ]
    assert not native.state.distributed and not native.state.workspace
    assert worker.device is None and worker.model_runner is None
    worker.shutdown()
    native.workspace.reset_workspace_manager.assert_called_once()


@pytest.mark.parametrize(
    "step", ["distributed", "model_parallel", "workspace", "runner", "load_model"]
)
def test_partial_startup_rolls_back(native, monkeypatch, step):
    worker = make_worker(native)

    def fail_after(partial=None):
        def fail(*args, **kwargs):
            if partial is not None:
                partial(*args, **kwargs)
            raise RuntimeError("startup failed")

        return fail

    if step == "distributed":
        init = native.distributed.init_distributed_environment
        init.side_effect = fail_after(init.side_effect)
    elif step == "model_parallel":
        native.distributed.ensure_model_parallel_initialized.side_effect = fail_after()
    elif step == "workspace":
        init = native.workspace.init_workspace_manager
        init.side_effect = fail_after(init.side_effect)
    elif step == "runner":
        monkeypatch.setattr(worker, "_make_model_runner", fail_after())
    else:
        native.native_loader.load_weights.side_effect = fail_after()

    with pytest.raises(RuntimeError, match="startup failed"):
        worker.init_device()
        worker.load_model()
    assert not native.state.distributed and not native.state.workspace
    assert worker.device is None and worker.model_runner is None
    native.distributed.destroy_model_parallel.assert_called_once()
    native.distributed.destroy_distributed_environment.assert_called_once()
    if step in ("workspace", "runner", "load_model"):
        native.workspace.reset_workspace_manager.assert_called_once()
    worker.shutdown()
    native.distributed.destroy_distributed_environment.assert_called_once()


def test_worker_does_not_initialize_without_hccl(native):
    native.torch.distributed.is_backend_available.return_value = False
    with pytest.raises(RuntimeError, match="HCCL"):
        make_worker(native).init_device()
    native.distributed.init_distributed_environment.assert_not_called()
    native.npu.set_device.assert_not_called()


def test_worker_rejects_wrong_rank_and_soc(native):
    with pytest.raises(ValueError, match="rank 0"):
        make_worker(native, rank=1).init_device()
    native.npu.get_soc_version.return_value = 250
    with pytest.raises(RuntimeError, match="requires A2"):
        make_worker(native).init_device()
    native.distributed.init_distributed_environment.assert_not_called()


def test_worker_rejects_gloo_fallback(native):
    native.torch.distributed.get_backend.return_value = "gloo"
    with pytest.raises(RuntimeError, match="did not select HCCL"):
        make_worker(native).init_device()
    native.distributed.ensure_model_parallel_initialized.assert_not_called()
    assert not native.state.distributed


def test_platform_selects_native_eager_attention(native, monkeypatch):
    backend = type("AscendAttentionBackend", (), {"__module__": "vllm_gr_ascend.attention"})
    monkeypatch.setitem(
        sys.modules,
        "vllm_gr_ascend.attention",
        SimpleNamespace(AscendAttentionBackend=backend),
    )
    assert native.platform.get_attn_backend_cls(None, object()) == (
        "vllm_gr_ascend.attention.AscendAttentionBackend"
    )
    with pytest.raises(ValueError, match="Unsupported Ascend Attention backend"):
        native.platform.get_attn_backend_cls(SimpleNamespace(name="CUDA"), object())
