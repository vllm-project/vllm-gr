# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Exercise Qwen3.5 hybrid Beam admission before any worker or cache allocation."""

import json
from dataclasses import asdict
from types import SimpleNamespace
from typing import Any

import pytest
from msgspec.structs import replace

from tests.helpers.beam_requests import make_batch_request, make_multi_batch_request
from tests.helpers.cuda_platform import CudaGRPlatform
from tests.helpers.gr_config import SchedulerConfigStub, fixed_beam_mapping
from tests.helpers.qwen35_kv import qwen35_model_config
from vllm_gr.config import GRConfig
from vllm_gr.config.execution import (
    validate_gr_execution_config,
    validate_user_kv_startup,
)
from vllm_gr.config.parser import resolve_startup_config
from vllm_gr.models import get_beam_model_spec
from vllm_gr.platforms.interface import GRPlatform
from vllm_gr.v1.beam.admission import (
    beam_limits,
    get_local_beam_limits,
    verify_hybrid_beam_limits,
)
from vllm_gr.v1.engine.beam_admission import validate_gr_request

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def _config(
    monkeypatch: pytest.MonkeyPatch,
    *,
    moe: bool = False,
    deployment: dict[str, object] | None = None,
) -> SimpleNamespace:
    platform = CudaGRPlatform()
    monkeypatch.setattr("vllm_gr.platforms.get_current_gr_platform", lambda: platform)
    model_config = qwen35_model_config(moe=moe)
    model_config.max_model_len = 512
    config = SimpleNamespace(
        additional_config={},
        device_config=SimpleNamespace(device_type="cuda"),
        scheduler_config=SchedulerConfigStub(
            async_scheduling=True, disable_hybrid_kv_cache_manager=False, max_num_batched_tokens=512
        ),
        model_config=model_config,
        cache_config=SimpleNamespace(enable_prefix_caching=False, mamba_ssm_cache_dtype="float32"),
    )
    gr, _, _ = resolve_startup_config(
        {"attention-config": {"backend": "CUSTOM"}},
        {
            "beam_batch_sizes": [1],
            "beam_width": [4],
            "candidate_width": [4],
            "max_decode_steps": 1,
            "constraint_mode": "none",
            "beam_graph_enabled": False,
            "prefill_graph_enabled": False,
            "worker_decision": True,
            **(deployment or {}),
        },
    )
    gr.write_to_vllm_config(config)
    return config


@pytest.mark.parametrize(  # type: ignore[misc]
    ("moe", "architecture"),
    [(False, "Qwen3_5ForCausalLM"), (True, "Qwen3_5MoeForCausalLM")],
)
def test_qwen35_text_and_language_only_wrapper(
    monkeypatch: pytest.MonkeyPatch, moe: bool, architecture: str
) -> None:
    config = _config(monkeypatch, moe=moe)
    model = config.model_config
    wrapper = verify_hybrid_beam_limits(config)
    assert wrapper.is_moe is moe
    assert beam_limits(config).execution_mode == "prefill_only"
    validate_gr_execution_config(config)
    model.architecture = architecture
    model.is_multimodal_model = False
    model.multimodal_config = None
    assert get_beam_model_spec(model).layers == wrapper.layers
    assert beam_limits(config).execution_mode == "prefill_only"
    validate_gr_execution_config(config)


def test_reject_disabled_v2(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config(monkeypatch)
    config.use_v2_model_runner = False
    with pytest.raises(ValueError, match="CUDA V2"):
        validate_gr_execution_config(config)


@pytest.mark.parametrize(  # type: ignore[misc]
    ("field", "value"),
    [
        ("model_type", "qwen3_5_moe_text"),
        ("num_key_value_heads", 3),
        ("num_attention_heads", 0),
        ("head_dim", 96),
        ("head_dim", 512),
        ("linear_num_value_heads", 17),
        ("linear_num_key_heads", 0),
        ("linear_key_head_dim", 512),
        ("linear_conv_kernel_dim", 1),
        ("linear_conv_kernel_dim", 8),
        ("layer_types", ["full_attention"] * 24),
    ],
)
def test_reject_invalid_hybrid_layers(
    monkeypatch: pytest.MonkeyPatch, field: str, value: object
) -> None:
    config = _config(monkeypatch)
    setattr(config.model_config.hf_text_config, field, value)
    with pytest.raises(ValueError, match="hybrid Beam|Qwen3.5"):
        validate_gr_execution_config(config)


@pytest.mark.parametrize("moe", [False, True])  # type: ignore[misc]
def test_hybrid_admission_uses_layer_capabilities(
    monkeypatch: pytest.MonkeyPatch, moe: bool
) -> None:
    config = _config(monkeypatch, moe=moe)
    text = config.model_config.hf_text_config
    text.layer_types = [
        "full_attention",
        "linear_attention",
        "full_attention",
        "linear_attention",
        "linear_attention",
    ]
    text.num_hidden_layers = len(text.layer_types)
    text.hidden_size = 1536
    text.num_attention_heads = 12
    text.num_key_value_heads = 4
    text.head_dim = 128
    text.linear_num_key_heads = 8
    text.linear_num_value_heads = 16
    assert beam_limits(config).execution_mode == "prefill_only"
    validate_gr_execution_config(config)


def test_cuda_rejects_inconsistent_full_attention_pool_dimensions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(monkeypatch)
    model = config.model_config
    arch = SimpleNamespace(total_num_attention_heads=8, total_num_kv_heads=2, head_size=256)
    model.model_arch_config = [arch] * model.hf_text_config.num_hidden_layers
    model.model_arch_config[3] = SimpleNamespace(
        total_num_attention_heads=16, total_num_kv_heads=2, head_size=256
    )
    with pytest.raises(ValueError, match="does not support hybrid Beam"):
        get_local_beam_limits(config, CudaGRPlatform())


@pytest.mark.parametrize("moe", [False, True])  # type: ignore[misc]
def test_reject_vision_inputs(monkeypatch: pytest.MonkeyPatch, moe: bool) -> None:
    config = _config(monkeypatch, moe=moe)
    config.model_config.multimodal_config.language_model_only = False
    with pytest.raises(ValueError, match="hybrid Beam|Qwen3.5"):
        validate_gr_execution_config(config)


@pytest.mark.parametrize("moe", [False, True])  # type: ignore[misc]
def test_reject_language_only_wrapper_with_mm_embeds(
    monkeypatch: pytest.MonkeyPatch, moe: bool
) -> None:
    config = _config(monkeypatch, moe=moe)
    model = config.model_config
    # vLLM keeps multimodal input support when embeddings can bypass the encoder.
    model.multimodal_config.enable_mm_embeds = True
    model.supports_multimodal_inputs = True
    with pytest.raises(ValueError, match="multimodal inputs"):
        get_local_beam_limits(config, CudaGRPlatform())


@pytest.mark.parametrize("moe", [False, True])  # type: ignore[misc]
def test_cuda_hybrid_requires_worker_decision(monkeypatch: pytest.MonkeyPatch, moe: bool) -> None:
    config = _config(monkeypatch, moe=moe, deployment={"worker_decision": False})
    with pytest.raises(ValueError, match="worker_decision=True"):
        get_local_beam_limits(config, CudaGRPlatform())


@pytest.mark.parametrize(  # type: ignore[misc]
    ("section", "field", "value", "error"),
    [
        ("device_config", "device_type", "cpu", "CUDA V2"),
        ("scheduler_config", "async_scheduling", False, "async_scheduling"),
        ("scheduler_config", "enable_chunked_prefill", True, "chunked_prefill"),
        ("scheduler_config", "disable_hybrid_kv_cache_manager", True, "hybrid KV"),
        ("model_config", "dtype", "torch.float16", "BF16"),
        ("model_config", "quantization", "fp8", "quantization"),
        ("cache_config", "cache_dtype", "fp8", "BF16"),
        ("cache_config", "mamba_cache_dtype", "float16", "BF16"),
        ("cache_config", "mamba_ssm_cache_dtype", "bfloat16", "FP32 SSM"),
        ("cache_config", "use_replayssm", True, "ReplaySSM"),
    ],
)
def test_reject_unsupported_runtime(
    monkeypatch: pytest.MonkeyPatch, section: str, field: str, value: object, error: str
) -> None:
    config = _config(monkeypatch)
    setattr(getattr(config, section), field, value)
    with pytest.raises(ValueError, match=error):
        validate_gr_execution_config(config)


@pytest.mark.parametrize(  # type: ignore[misc]
    ("field", "value", "error"),
    [
        ("max_decode_steps", 9, "max_decode_steps"),
        ("sid_stage_vocab", True, "sid_stage_vocab"),
        ("dense_prefill", "fa2", "dense prefill"),
        ("prefix_policy", "auto", "prefix caching"),
    ],
)
def test_reject_unsupported_deployment(
    monkeypatch: pytest.MonkeyPatch, field: str, value: object, error: str
) -> None:
    config = _config(monkeypatch, deployment={field: value})
    with pytest.raises(ValueError, match=error):
        validate_gr_execution_config(config)


@pytest.mark.parametrize("steps", [1, 3])  # type: ignore[misc]
def test_hybrid_requires_deployment_widths(monkeypatch: pytest.MonkeyPatch, steps: int) -> None:
    deployment: dict[str, object] = dict(
        beam_max_width=4, beam_width=None, candidate_width=None, max_decode_steps=steps
    )
    config = _config(monkeypatch, deployment=deployment)
    with pytest.raises(ValueError, match="candidate_width"):
        validate_gr_execution_config(config)


def _table_deployment(capacity: int) -> dict[str, Any]:
    deployment: dict[str, Any] = fixed_beam_mapping("/tmp/table.safetensors")["gr"]
    deployment.update(beam_batch_sizes=[1, 2], beam_width=[4] * 3, candidate_width=[4] * 3)
    deployment["constraint_table"].update(backend="cuda", max_top_k=capacity)
    return deployment


def test_hybrid_table_requires_three_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    deployment = _table_deployment(4)
    config = _config(monkeypatch, deployment=deployment)
    validate_gr_execution_config(config)
    for make_request in (make_batch_request, make_multi_batch_request):
        validate_gr_request(make_request(3), config=config)
        with pytest.raises(ValueError, match="depth"):
            validate_gr_request(make_request(2), config=config)
    with pytest.raises(ValueError, match="max_decode_steps=3"):
        validate_gr_execution_config(
            _config(monkeypatch, deployment={**deployment, "max_decode_steps": 8})
        )
    validate_gr_execution_config(
        _config(monkeypatch, deployment={**deployment, "beam_width": [4, 8, 4]})
    )


@pytest.mark.parametrize("capacity", [4, 8])  # type: ignore[misc]
def test_hybrid_table_checks_declared_k_before_scheduling(
    monkeypatch: pytest.MonkeyPatch, capacity: int
) -> None:
    from vllm_gr.entrypoints.beam_search.exceptions import BeamSearchRequestError
    from vllm_gr.entrypoints.beam_search.input_processor import _validate_request
    from vllm_gr.v1.beam.batch_contracts import GRAdmissionError
    from vllm_gr.v1.engine.core import _validate_gr_submission

    config = _config(monkeypatch, deployment=_table_deployment(capacity))
    core = SimpleNamespace(vllm_config=config, scheduler=SimpleNamespace(gr_trie_count=1))
    batch = make_multi_batch_request()
    # The second stage samples only four columns, but the declared K is eight.
    params = replace(batch.beam_params, per_parent_beam_widths=(4, 8, 1))
    request = replace(batch, beam_params=params)
    if capacity == 4:
        error = "candidate_width=8.*max_top_k=4"
        with pytest.raises(BeamSearchRequestError, match=error):
            _validate_request(request, config)
        with pytest.raises(GRAdmissionError, match=error):
            _validate_gr_submission(core, request)
        request = replace(batch, beam_params=replace(params, per_parent_beam_widths=(4, 4, 1)))
    _validate_request(request, config)
    _validate_gr_submission(core, request)


def test_reject_mismatched_moe_architecture(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config(monkeypatch, moe=True)
    config.model_config.is_moe = False
    with pytest.raises(ValueError, match="MoE configuration conflicts"):
        get_local_beam_limits(config, CudaGRPlatform())


@pytest.mark.parametrize("moe", [False, True])  # type: ignore[misc]
def test_only_explicit_platform_support_allows_hybrid_beam(
    monkeypatch: pytest.MonkeyPatch, moe: bool
) -> None:
    from tests.helpers.rocm_platform import RocmGRPlatform

    config = _config(monkeypatch, moe=moe)

    class UnsupportedPlatform(GRPlatform):  # type: ignore[misc]
        device_type = "cuda"

    for platform in (UnsupportedPlatform(), RocmGRPlatform()):
        with pytest.raises(ValueError, match="does not support hybrid Beam"):
            get_local_beam_limits(config, platform)

    class VendorPlatform(GRPlatform):  # type: ignore[misc]
        device_type = "vendor"

        def get_hybrid_beam_execution_mode(self, vllm_config: Any, model_spec: Any) -> str:
            assert model_spec.is_moe is moe
            return "prefill_only"

    config.device_config.device_type = "vendor"
    config.model_config.dtype = "torch.float16"
    limits = get_local_beam_limits(config, VendorPlatform())
    validate_gr_execution_config(config, execution_mode=limits.execution_mode)


@pytest.mark.parametrize("moe", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("max_steps", "mode"), [(1, "prefill_only"), (3, "hybrid_decode")]
)
def test_remote_frontend_uses_published_mode(
    monkeypatch: pytest.MonkeyPatch, moe: bool, max_steps: int, mode: str
) -> None:
    from vllm_gr.entrypoints.beam_search.input_processor import _validate_request

    config = _config(monkeypatch, moe=moe, deployment={"max_decode_steps": max_steps})
    limits = get_local_beam_limits(config, CudaGRPlatform())
    config.additional_config["vllm_gr_limits"] = json.loads(json.dumps(asdict(limits)))
    assert beam_limits(config).execution_mode == mode

    def unavailable() -> None:
        raise AssertionError("the remote frontend must not discover a device plugin")

    monkeypatch.setattr("vllm_gr.platforms.get_current_gr_platform", unavailable)
    _validate_request(make_batch_request(max_steps), config)


@pytest.mark.parametrize("field", ["platform_class", "execution_mode"])  # type: ignore[misc]
def test_execution_rechecks_local_limits(monkeypatch: pytest.MonkeyPatch, field: str) -> None:
    config = _config(monkeypatch)
    snapshot = asdict(beam_limits(config))
    config.additional_config["vllm_gr_limits"] = snapshot
    verify_hybrid_beam_limits(config)
    snapshot[field] = "default" if field == "execution_mode" else "another.platform"
    with pytest.raises(ValueError, match="published limits"):
        verify_hybrid_beam_limits(config)


def test_old_snapshot_only_works_for_uniform_models(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config(monkeypatch)
    snapshot = asdict(beam_limits(config))
    del snapshot["execution_mode"]
    config.additional_config["vllm_gr_limits"] = snapshot
    with pytest.raises(ValueError, match="uniform text decoder"):
        validate_gr_execution_config(config)
    config.model_config = SimpleNamespace(is_hybrid=False)
    assert beam_limits(config).execution_mode == "default"
    validate_gr_execution_config(config)
    snapshot["execution_mode"] = "unknown"
    with pytest.raises(ValueError, match="execution_mode"):
        beam_limits(config)


@pytest.mark.parametrize(  # type: ignore[misc]
    ("max_steps", "overrides"),
    [
        (1, {"dynamic_beam_widths": (2,)}),
        (1, {"dynamic_beam_widths": (4,)}),
        (1, {"per_parent_beam_widths": (4,)}),
        (1, {"candidate_width": 8}),
        (1, {"beam_width": 8}),
        (3, {"candidate_width": 8}),
        (3, {"beam_width": 8}),
        (3, {"candidate_width": 8, "per_parent_beam_widths": (4, 2, 1)}),
    ],
)
def test_hybrid_checks_actual_search_width(
    monkeypatch: pytest.MonkeyPatch, max_steps: int, overrides: dict[str, Any]
) -> None:
    config = _config(monkeypatch, deployment={"max_decode_steps": max_steps})
    request = make_batch_request(max_steps)
    request = replace(
        request, output_options=replace(request.output_options, num_return_sequences=2)
    )
    validate_gr_request(request, config=config)
    with pytest.raises(ValueError, match="beam_width|candidate_width"):
        validate_gr_request(
            replace(request, beam_params=replace(request.beam_params, **overrides)), config=config
        )


def test_hybrid_core_candidate_geometry(monkeypatch: pytest.MonkeyPatch) -> None:
    batch = make_batch_request()

    def check(config: SimpleNamespace, **fields: Any) -> None:
        params = replace(batch.beam_params, **fields)
        validate_gr_request(replace(batch, beam_params=params), config=config)

    # Direct Core requests do not inherit schedules. Omitting K samples 16
    # columns, but the configured K alone cannot fill 16 Prefill winners.
    growing = dict(max_decode_steps=3, beam_width=[4, 16, 8], candidate_width=[4] * 3)
    config = _config(monkeypatch, deployment=growing)
    validate_gr_execution_config(config)
    with pytest.raises(ValueError, match="candidate_width=4"):
        check(config, beam_width=16)
    with pytest.raises(ValueError, match="Prefill"):
        check(config, beam_width=16, candidate_width=4)
    check(config, beam_width=16, dynamic_beam_widths=(4, 4, 4))

    # A schedule equal to capacity also uses the fixed candidate buffers.
    fixed = dict(max_decode_steps=3, beam_width=[4] * 3, candidate_width=[4, 8, 8])
    config = _config(monkeypatch, deployment=fixed)
    validate_gr_execution_config(config)
    for widths in (None, (4, 4, 4)):
        with pytest.raises(ValueError, match="candidate_width=8"):
            check(config, dynamic_beam_widths=widths)
        check(config, dynamic_beam_widths=widths, candidate_width=8)
        # Explicit per-parent K uses dynamic buffers even at constant capacity.
        for per_parent in ((4, 4, 4), (4, 1, 4)):
            check(config, dynamic_beam_widths=widths, per_parent_beam_widths=per_parent)


@pytest.mark.parametrize("max_steps", [1, 3])  # type: ignore[misc]
@pytest.mark.parametrize("moe", [False, True])  # type: ignore[misc]
def test_hybrid_admits_only_listed_prompt_counts(
    monkeypatch: pytest.MonkeyPatch, max_steps: int, moe: bool
) -> None:
    config = _config(
        monkeypatch, moe=moe, deployment={"max_decode_steps": max_steps, "beam_batch_sizes": [2, 4]}
    )
    validate_gr_execution_config(config)
    request = make_multi_batch_request(max_steps)
    validate_gr_request(request, config=config)
    with pytest.raises(ValueError, match="batch size"):
        validate_gr_request(make_batch_request(max_steps), config=config)
    sampling_params = request.items[1].request.sampling_params
    assert sampling_params is not None
    sampling_params.extra_args = {"user_kv": {}}
    with pytest.raises(ValueError, match="User KV"):
        validate_gr_request(request, config=config)


@pytest.mark.parametrize("max_steps", [1, 3])  # type: ignore[misc]
def test_hybrid_rejects_user_kv_before_registration(
    monkeypatch: pytest.MonkeyPatch, max_steps: int
) -> None:
    config = _config(monkeypatch, deployment={"max_decode_steps": max_steps})
    request = make_batch_request(max_steps)
    sampling_params = request.items[0].request.sampling_params
    assert sampling_params is not None
    sampling_params.extra_args = {"user_kv": {}}
    with pytest.raises(ValueError, match="User KV"):
        validate_gr_request(request, config=config)
    validate_gr_request(
        request, config=_user_kv_config(monkeypatch, deployment={"max_decode_steps": max_steps})
    )


@pytest.mark.parametrize("steps", [1, 3])  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("moe", "constraint"), [(False, False), (True, False), (False, True)]
)
def test_prefix_caching_requires_dense_unconstrained_search(
    monkeypatch: pytest.MonkeyPatch, steps: int, moe: bool, constraint: bool
) -> None:
    deployment: dict[str, object] = {"max_decode_steps": steps}
    if constraint:
        steps = deployment["max_decode_steps"] = 3
        table = fixed_beam_mapping("/tmp/table.safetensors")["gr"]["constraint_table"]
        deployment |= {
            "beam_width": [4] * 3,
            "candidate_width": [4] * 3,
            "constraint_mode": "table",
            "constraint_table": {**table, "backend": "cuda"},
        }
    config = _config(monkeypatch, moe=moe, deployment=deployment)
    mode = "prefill_only" if steps == 1 else "hybrid_decode"
    validate_gr_execution_config(config, execution_mode=mode)
    config.cache_config.enable_prefix_caching = True
    if moe or constraint:
        with pytest.raises(ValueError, match="dense model and constraint_mode='none'"):
            validate_gr_execution_config(config, execution_mode=mode)
    else:
        validate_gr_execution_config(config, execution_mode=mode)


def _user_kv_config(
    monkeypatch: pytest.MonkeyPatch,
    *,
    moe: bool = False,
    deployment: dict[str, object] | None = None,
) -> SimpleNamespace:
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    user_kv = {"enabled": True, "namespace": "test", "max_users": 1, "max_blocks": 8}
    config = _config(
        monkeypatch,
        moe=moe,
        deployment={"max_decode_steps": 3, "user_kv": user_kv, **(deployment or {})},
    )
    config.cache_config.enable_prefix_caching = True
    return config


def test_hybrid_user_kv_accepts_dynamic_widths(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _user_kv_config(
        monkeypatch, deployment={"beam_width": [4, 2, 4], "candidate_width": [4, 1, 2]}
    )
    validate_user_kv_startup(config, CudaGRPlatform())
    request = make_batch_request()
    sampling = request.items[0].request.sampling_params
    assert sampling is not None
    sampling.extra_args = {"user_kv": {}}
    params = replace(
        request.beam_params, dynamic_beam_widths=(4, 2, 4), per_parent_beam_widths=(4, 1, 2)
    )
    validate_gr_request(replace(request, beam_params=params), config=config)


def test_hybrid_user_kv_requires_batch_invariant_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _user_kv_config(monkeypatch)
    validate_user_kv_startup(config, CudaGRPlatform())
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    with pytest.raises(ValueError, match="VLLM_BATCH_INVARIANT=1"):
        validate_user_kv_startup(config, CudaGRPlatform())


def test_hybrid_user_kv_requires_prefix_caching(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _user_kv_config(monkeypatch)
    config.cache_config.enable_prefix_caching = False
    with pytest.raises(ValueError, match="enable_prefix_caching=True"):
        validate_user_kv_startup(config, CudaGRPlatform())


@pytest.mark.parametrize(  # type: ignore[misc]
    ("field", "value", "error"),
    [
        ("prefix_policy", "auto", "prefix_policy"),
        ("beam_batch_sizes", [2], "requires 1 in gr.beam_batch_sizes"),
    ],
)
def test_hybrid_user_kv_keeps_deployment_limits(
    monkeypatch: pytest.MonkeyPatch, field: str, value: object, error: str
) -> None:
    config = _user_kv_config(monkeypatch, deployment={field: value})
    with pytest.raises(ValueError, match=error):
        validate_user_kv_startup(config, CudaGRPlatform())


@pytest.mark.parametrize(  # type: ignore[misc]
    ("prefill", "decode"), [(False, True), (True, False), (True, True)]
)
def test_hybrid_user_kv_accepts_cuda_graphs(
    monkeypatch: pytest.MonkeyPatch, prefill: bool, decode: bool
) -> None:
    from vllm.config import CompilationMode, CUDAGraphMode

    config = _user_kv_config(
        monkeypatch,
        deployment={"prefill_graph_enabled": prefill, "beam_graph_enabled": decode},
    )
    config.model_config.enforce_eager = False
    config.compilation_config = SimpleNamespace(
        mode=CompilationMode.NONE,
        cudagraph_mode=CUDAGraphMode.PIECEWISE if prefill else CUDAGraphMode.NONE,
    )
    validate_user_kv_startup(config, CudaGRPlatform())


def test_hybrid_user_kv_allows_larger_batches_for_other_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _user_kv_config(monkeypatch, deployment={"beam_batch_sizes": [1, 2]})
    validate_user_kv_startup(config, CudaGRPlatform())
    validate_gr_request(make_multi_batch_request(3), config=config)


def test_hybrid_user_kv_rejects_moe_and_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="dense model"):
        validate_user_kv_startup(_user_kv_config(monkeypatch, moe=True), CudaGRPlatform())
    table = fixed_beam_mapping("/tmp/table.safetensors")["gr"]["constraint_table"]
    deployment: dict[str, object] = {
        "beam_width": [4] * 3,
        "candidate_width": [4] * 3,
        "constraint_mode": "table",
        "constraint_table": {**table, "backend": "cuda"},
    }
    with pytest.raises(ValueError, match="constraint_mode='none'"):
        validate_user_kv_startup(
            _user_kv_config(monkeypatch, deployment=deployment), CudaGRPlatform()
        )


def test_hybrid_user_kv_requires_platform_support(monkeypatch: pytest.MonkeyPatch) -> None:
    class UnsupportedPlatform(GRPlatform):  # type: ignore[misc]
        def validate_user_kv_startup(self, config: Any) -> None:
            """Accept uniform models only."""

    with pytest.raises(ValueError, match="Hybrid Beam does not support User KV"):
        validate_user_kv_startup(_user_kv_config(monkeypatch), UnsupportedPlatform())


@pytest.mark.parametrize("moe", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("max_steps", "mode"), [(1, "prefill_only"), (2, "hybrid_decode"), (8, "hybrid_decode")]
)
def test_driver_selects_mode_before_publication(
    monkeypatch: pytest.MonkeyPatch, moe: bool, max_steps: int, mode: str
) -> None:
    from vllm.config.compilation import CompilationMode

    from vllm_gr.config.scheduler import GR_ASYNC_SCHEDULER
    from vllm_gr.engine import arg_utils

    config = _config(
        monkeypatch, moe=moe, deployment={"worker_decision": None, "max_decode_steps": max_steps}
    )
    args = SimpleNamespace(additional_config=config.additional_config.copy())
    config.compilation_config = SimpleNamespace(mode=CompilationMode.NONE)
    config.additional_config["vllm_gr_limits"] = {"execution_mode": "obsolete"}
    monkeypatch.setattr(arg_utils, "origin_create_engine_config", lambda *args: config)
    monkeypatch.setattr(arg_utils, "get_current_gr_platform", CudaGRPlatform)
    engine_config = arg_utils.create_engine_config(args)
    assert GRConfig.from_vllm_config(engine_config).beam_worker_decision is True
    assert engine_config.scheduler_config.scheduler_cls == GR_ASYNC_SCHEDULER
    assert engine_config.additional_config["vllm_gr_limits"]["execution_mode"] == mode
    verify_hybrid_beam_limits(engine_config)


def test_hybrid_decode_request_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config(monkeypatch, deployment={"max_decode_steps": 8})
    limits = get_local_beam_limits(config, CudaGRPlatform())
    config.additional_config["vllm_gr_limits"] = json.loads(json.dumps(asdict(limits)))
    assert beam_limits(config).execution_mode == "hybrid_decode"
    validate_gr_execution_config(config)
    for steps in range(1, 9):
        validate_gr_request(make_batch_request(steps), config=config)
    with pytest.raises(ValueError, match="Decode steps"):
        validate_gr_request(make_batch_request(9), config=config)
    with pytest.raises(ValueError, match="max_decode_steps"):
        validate_gr_execution_config(config, execution_mode="prefill_only")


def test_only_decode_requires_four_tap_gdn(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config(monkeypatch)
    config.model_config.hf_text_config.linear_conv_kernel_dim = 3
    validate_gr_execution_config(config)
    config = _config(monkeypatch, deployment={"max_decode_steps": 2})
    config.model_config.hf_text_config.linear_conv_kernel_dim = 3
    with pytest.raises(ValueError, match="hybrid Beam"):
        validate_gr_execution_config(config)


@pytest.mark.parametrize("steps", [1, 3])  # type: ignore[misc]
@pytest.mark.parametrize("moe", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "mode", ["NONE", "PIECEWISE", "FULL", "FULL_AND_PIECEWISE", "FULL_DECODE_ONLY"]
)
def test_hybrid_prefill_uses_common_graph_modes(
    monkeypatch: pytest.MonkeyPatch, steps: int, moe: bool, mode: str
) -> None:
    from vllm.config import CompilationMode, CUDAGraphMode

    config = _config(
        monkeypatch, moe=moe, deployment={"prefill_graph_enabled": True, "max_decode_steps": steps}
    )
    config.model_config.enforce_eager = False
    config.compilation_config = SimpleNamespace(
        mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode[mode]
    )
    validate_gr_execution_config(config)
    assert beam_limits(config).execution_mode == ("prefill_only" if steps == 1 else "hybrid_decode")
    config.compilation_config.mode = CompilationMode.VLLM_COMPILE
    with pytest.raises(ValueError, match="native"):
        validate_gr_execution_config(config)


@pytest.mark.parametrize("moe", [False, True])  # type: ignore[misc]
def test_hybrid_decode_graph_is_independent_of_native_graphs(
    monkeypatch: pytest.MonkeyPatch, moe: bool
) -> None:
    from vllm.config import CompilationMode, CUDAGraphMode

    config = _config(
        monkeypatch,
        moe=moe,
        deployment={"max_decode_steps": 3, "beam_graph_enabled": True},
    )
    config.compilation_config = SimpleNamespace(
        mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.NONE
    )
    config.model_config.enforce_eager = False
    validate_gr_execution_config(config)
    assert beam_limits(config).execution_mode == "hybrid_decode"
    config.compilation_config.mode = CompilationMode.VLLM_COMPILE
    with pytest.raises(ValueError, match="native"):
        validate_gr_execution_config(config)
    config.compilation_config.mode = CompilationMode.NONE
    config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL
    with pytest.raises(ValueError, match="native"):
        validate_gr_execution_config(config)


@pytest.mark.parametrize(  # type: ignore[misc]
    ("eager", "enabled", "steps", "expected"),
    [
        (True, True, 3, False),
        (False, False, 3, False),
        (False, True, 1, False),
        (False, True, 3, True),
    ],
)
def test_hybrid_uses_common_decode_capture_policy(
    monkeypatch: pytest.MonkeyPatch, eager: bool, enabled: bool, steps: int, expected: bool
) -> None:
    from vllm.config import CompilationMode, CUDAGraphMode

    from vllm_gr.v1.worker.gr_startup import _capture_enabled

    config = _config(
        monkeypatch, deployment={"max_decode_steps": steps, "beam_graph_enabled": enabled}
    )
    config.model_config.enforce_eager = eager
    config.compilation_config = SimpleNamespace(
        mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.NONE
    )
    validate_gr_execution_config(config)
    worker = SimpleNamespace(vllm_config=config, model_config=config.model_config)
    assert _capture_enabled(worker) is expected
