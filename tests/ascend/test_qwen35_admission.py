# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host admission checks for the single-prompt Qwen3.5 Beam path."""

from dataclasses import asdict, replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode
from vllm.config.multimodal import MultiModalConfig

from vllm_gr.config.execution import validate_gr_execution_config
from vllm_gr.config.models import DeploymentOptions, GRConfig, UserKVConfig
from vllm_gr.config.parser import resolve_startup_config
from vllm_gr.models import model_features
from vllm_gr.platforms.errors import GRDeviceRequestError
from vllm_gr.platforms.npu.gr_platform import AscendGRPlatform
from vllm_gr.platforms.npu.model_runner import AscendModelRunner
from vllm_gr.platforms.npu.platform import AscendPlatform, require_single_rank
from vllm_gr.v1.beam.admission import beam_limits, verify_hybrid_beam_limits

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


@pytest.fixture(autouse=True)  # type: ignore[misc]
def _native_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("vllm_gr.platforms.get_current_gr_platform", AscendGRPlatform)


def _dense_config(
    *, wrapper: bool = True, graph: bool = False, width: int = 128, bucket: int = 10240
) -> SimpleNamespace:
    text = SimpleNamespace(
        model_type="qwen3_5_text",
        hidden_size=1024,
        intermediate_size=3584,
        num_hidden_layers=24,
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 6,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=256,
        linear_num_key_heads=16,
        linear_num_value_heads=16,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
    )
    config = SimpleNamespace(
        additional_config={},
        device_config=SimpleNamespace(device_type="npu"),
        parallel_config=SimpleNamespace(
            worker_cls="vllm_gr.platforms.npu.worker.AscendWorker",
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_expert_parallel=False,
        ),
        scheduler_config=SimpleNamespace(
            async_scheduling=True,
            enable_chunked_prefill=False,
            max_num_seqs=1,
            max_num_batched_tokens=10248,
        ),
        cache_config=SimpleNamespace(
            enable_prefix_caching=False, mamba_cache_dtype="auto", mamba_ssm_cache_dtype="bfloat16"
        ),
        model_config=SimpleNamespace(
            architecture="Qwen3_5ForConditionalGeneration",
            hf_config=SimpleNamespace(model_type="qwen3_5", text_config=text),
            hf_text_config=text,
            is_hybrid=True,
            is_multimodal_model=True,
            multimodal_config=MultiModalConfig(language_model_only=True),
            enforce_eager=True,
            dtype=torch.bfloat16,
        ),
    )
    model = config.model_config
    if not wrapper:
        model.architecture = "Qwen3_5ForCausalLM"
        model.hf_config = model.hf_text_config
        model.multimodal_config = None
        model.is_multimodal_model = False
    if graph:
        model.enforce_eager = False
        model.max_model_len = bucket + 8
        _graph_plan((width,) * 3, (width,) * 3, bucket).write_to_vllm_config(config)
        return config
    GRConfig(
        beam_max_width=128, deployment=DeploymentOptions(beam_batch_sizes=(1,))
    ).write_to_vllm_config(config)
    return config


def _assert_rejected(config: SimpleNamespace, error: str = "Qwen3.5|hybrid Beam") -> None:
    with pytest.raises(ValueError, match=error):
        validate_gr_execution_config(config)


@pytest.mark.parametrize(  # type: ignore[misc]
    "wrapper,graph",
    [(True, None), (False, None), (True, (128, 10240)), (False, (128, 10240)), (True, (64, 1024))],
)
def test_dense_08b_admission(wrapper: bool, graph: tuple[int, int] | None) -> None:
    if graph:
        width, bucket = graph
        config = _dense_config(wrapper=wrapper, graph=True, width=width, bucket=bucket)
    else:
        config = _dense_config(wrapper=wrapper)
    model = config.model_config
    assert not any(model_features(model.hf_config.model_type))
    validate_gr_execution_config(config)
    platform = AscendGRPlatform()
    platform.check_and_update_gr_config(config)
    limits = beam_limits(config, platform=platform)
    assert limits.execution_mode == "hybrid_decode"
    assert limits.gdn_state_owner == "session"
    assert not limits.requires_fixed_prefill_widths and limits.requires_fp32_temperature
    assert (limits.local_kv_heads, limits.head_size) == (2, 256)
    if graph:
        platform.validate_gr_request(config, _request(bucket, width))
        for invalid in (bucket - 1, bucket + 1):
            with pytest.raises(GRDeviceRequestError, match=f"exactly {bucket}"):
                platform.validate_gr_request(config, _request(invalid, width))
        platform.validate_gr_request(config, _request(bucket, width))


@pytest.mark.parametrize(  # type: ignore[misc]
    "field,value",
    [
        ("model_type", "qwen3_5_moe_text"),
        ("hidden_size", 2048),
        ("num_hidden_layers", 28),
        ("intermediate_size", 4096),
        ("num_attention_heads", 16),
        ("num_key_value_heads", 4),
        ("head_dim", 128),
        ("linear_num_key_heads", 8),
        ("linear_num_value_heads", 32),
        ("linear_key_head_dim", 64),
        ("linear_value_head_dim", 64),
        ("linear_conv_kernel_dim", 3),
        ("linear_allow_neg_eigval", True),
        ("output_gate_type", "gelu"),
        ("layer_types", ["full_attention"] * 24),
    ],
)
def test_dense_08b_excludes_other_geometries(field: str, value: object) -> None:
    config = _dense_config()
    setattr(config.model_config.hf_text_config, field, value)
    _assert_rejected(config)


def test_reject_per_layer_head_override() -> None:
    config = _dense_config()
    layer = SimpleNamespace(total_num_attention_heads=8, total_num_kv_heads=2, head_size=256)
    arch = config.model_config.model_arch_config = [layer] * 24
    arch[7] = SimpleNamespace(total_num_attention_heads=8, total_num_kv_heads=4, head_size=256)
    _assert_rejected(config)
    arch[7] = layer
    config.model_config.hf_text_config.num_key_value_heads = 4
    _assert_rejected(config)


def test_dense_path_rejects_moe_checkpoint() -> None:
    config = _dense_config()
    model = config.model_config
    model.architecture = "Qwen3_5MoeForConditionalGeneration"
    model.hf_config.model_type = "qwen3_5_moe"
    model.hf_text_config.model_type = "qwen3_5_moe_text"
    _assert_rejected(config)


@pytest.mark.parametrize(  # type: ignore[misc]
    "media", [{"image": 0}, {"video": 0}, {"image": 1, "video": 0}, None]
)
def test_media_or_precomputed_embeddings_are_rejected(media: dict[str, int] | None) -> None:
    config = _dense_config()
    config.model_config.supports_multimodal_inputs = True
    config.model_config.multimodal_config = (
        MultiModalConfig(limit_per_prompt=media)
        if media is not None
        else MultiModalConfig(language_model_only=True, enable_mm_embeds=True)
    )
    _assert_rejected(config)


@pytest.mark.parametrize("wrapper", [True, False])  # type: ignore[misc]
def test_mismatched_architecture_is_rejected(wrapper: bool) -> None:
    config = _dense_config(wrapper=wrapper)
    config.model_config.architecture = (
        "Qwen3_5ForCausalLM" if wrapper else "Qwen3_5ForConditionalGeneration"
    )
    _assert_rejected(config)


@pytest.mark.parametrize("soc", [220, 225, 260, 999])  # type: ignore[misc]
def test_runner_registers_the_checkpoint_type(monkeypatch: pytest.MonkeyPatch, soc: int) -> None:
    from vllm_gr.platforms.npu import ops

    config = _dense_config()
    config.model_config.quantization = None
    config.load_config = SimpleNamespace(device=None)
    runner = AscendModelRunner(config, torch.device("cpu"))
    register = Mock(side_effect=RuntimeError("stop before weight loading"))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(get_soc_version=lambda: soc), raising=False)
    monkeypatch.setattr(ops, "register_model_ops", register)
    if soc != 260:
        with pytest.raises(NotImplementedError, match=rf"does not support SoC {soc}$"):
            runner.load_model()
        register.assert_not_called()
        return
    config.cache_config.mamba_ssm_cache_dtype = "float32"
    with pytest.raises(ValueError, match="mamba_ssm_cache_dtype"):
        runner.load_model()
    register.assert_not_called()
    config.cache_config.mamba_ssm_cache_dtype = "bfloat16"
    conv = SimpleNamespace(causal_conv1d_fn=Mock(), causal_conv1d_update=Mock())
    modules = {"cann_ops_transformer.ops": conv}
    monkeypatch.setattr("vllm_gr.platforms.npu.qwen35.config.import_module", modules.__getitem__)
    for name in ("causal_conv1d_fn", "causal_conv1d_update"):
        with monkeypatch.context() as missing:
            missing.delattr(conv, name)
            with pytest.raises(RuntimeError, match=name):
                runner.load_model()
            register.assert_not_called()
    with pytest.raises(RuntimeError, match="stop before weight loading"):
        runner.load_model()
    register.assert_called_once_with("qwen3_5")


def test_prefill_state_is_profiled_once(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.platforms.npu.beam_runner import AscendBeamExecution
    from vllm_gr.platforms.npu.ops import warmup

    config = _dense_config()
    config.model_config.max_model_len = 10240
    config.compilation_config = CompilationConfig(mode=CompilationMode.NONE)
    runner = AscendModelRunner(config, torch.device("cpu"))
    gr = GRConfig.from_vllm_config(config)
    runner.beam_execution = AscendBeamExecution(runner, replace(gr, beam_max_decode_steps=1), {})
    assert runner.beam_execution.suffix_memory_bytes() == 0
    events: list[str] = []
    runner.model = Mock(clear_gdn_state=lambda: events.append("release"))
    monkeypatch.setattr(runner, "_profile_tokens", lambda _: events.append("prefill"))
    monkeypatch.setattr(warmup, "warmup_beam_ops", lambda _: events.append("select"))
    runner.profile_run()
    assert events == ["prefill", "select", "release"]


def test_eager_gdn_stats_count_executed_layers() -> None:
    config = _dense_config()
    runner = AscendModelRunner(config, torch.device("cpu"))
    first = SimpleNamespace(native_conv_calls=1)
    second = SimpleNamespace(native_conv_calls=1)
    runner.model = torch.nn.Module()
    runner.model.gdn_layers = (first, second)
    before = runner.gr_graph_status()
    assert not before["any_graph_captured"]
    for layer in (first, second):
        layer.native_conv_calls += 3
    first.delta_calls = 2
    after = runner.gr_graph_status()
    assert before["eager_gdn_stats"] == {"gdn_layers": 2, "native_conv_calls": 2, "delta_calls": 0}
    assert after["eager_gdn_stats"] == {"gdn_layers": 2, "native_conv_calls": 8, "delta_calls": 2}
    config.model_config.hf_config.model_type = "qwen3_moe"
    assert "eager_gdn_stats" not in runner.gr_graph_status()


@pytest.mark.parametrize(  # type: ignore[misc]
    "conv,ssm,accepted",
    [
        ("auto", "auto", False),
        ("auto", "float32", False),
        ("float32", "bfloat16", False),
        ("bfloat16", "float16", False),
        ("auto", "bfloat16", True),
        ("bfloat16", "bfloat16", True),
    ],
)
def test_qwen35_state_dtypes(conv: str, ssm: str, accepted: bool) -> None:
    from vllm.model_executor.models.config import Qwen3_5ForConditionalGenerationConfig

    config = _dense_config()
    config.model_config.hf_text_config.mamba_ssm_dtype = "float32"
    config.cache_config.mamba_cache_dtype = conv
    config.cache_config.mamba_ssm_cache_dtype = ssm
    Qwen3_5ForConditionalGenerationConfig.verify_and_update_config(config)
    resolved = "float32" if ssm == "auto" else ssm
    assert config.cache_config.mamba_ssm_cache_dtype == resolved
    if accepted:
        validate_gr_execution_config(config)
    else:
        _assert_rejected(config, "mamba_cache_dtype.*mamba_ssm_cache_dtype")
    assert config.cache_config.mamba_ssm_cache_dtype == resolved


def test_session_gdn_rechecks_published_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _dense_config()
    snapshot = asdict(beam_limits(config))
    config.additional_config["vllm_gr_limits"] = snapshot
    with monkeypatch.context() as remote:
        remote.setattr("vllm_gr.platforms.get_current_gr_platform", lambda: pytest.fail("probe"))
        validate_gr_execution_config(config)
    verify_hybrid_beam_limits(config)
    config.model_config.hf_text_config.head_dim = 128
    with pytest.raises(ValueError, match="does not support hybrid Beam"):
        verify_hybrid_beam_limits(config)
    config.model_config.hf_text_config.head_dim = 256
    for field, value in (
        ("execution_mode", "prefill_only"),
        ("gdn_state_owner", "native"),
        ("requires_fixed_prefill_widths", True),
        ("requires_fp32_temperature", False),
    ):
        config.additional_config["vllm_gr_limits"] = {**snapshot, field: value}
        with pytest.raises(ValueError, match="differs from the published limits"):
            verify_hybrid_beam_limits(config)


@pytest.mark.parametrize("eager", [True, False])  # type: ignore[misc]
@pytest.mark.parametrize("wrapper", [True, False])  # type: ignore[misc]
def test_qwen35_uses_native_graph_defaults(eager: bool, wrapper: bool) -> None:
    config = _dense_config(wrapper=wrapper, graph=not eager)
    compilation = config.compilation_config = CompilationConfig()
    for _ in range(2):  # Reapplying explicit NONE must be idempotent.
        AscendPlatform.apply_config_platform_defaults(config)
        assert compilation.mode == CompilationMode.NONE
        assert compilation.cudagraph_mode == CUDAGraphMode.NONE
        assert config.model_config.enforce_eager is eager

    config.model_config.hf_config.model_type = "qwen3_moe"
    config.compilation_config = CompilationConfig()
    AscendPlatform.apply_config_platform_defaults(config)
    expected_mode = CompilationMode.NONE if eager else CompilationMode.VLLM_COMPILE
    expected_graph = CUDAGraphMode.NONE if eager else CUDAGraphMode.PIECEWISE
    assert config.compilation_config.mode == expected_mode
    assert config.compilation_config.cudagraph_mode == expected_graph


@pytest.mark.parametrize(  # type: ignore[misc]
    "field,value",
    [("mode", CompilationMode.VLLM_COMPILE), ("cudagraph_mode", CUDAGraphMode.PIECEWISE)],
)
def test_qwen35_rejects_explicit_compilation(field: str, value: object) -> None:
    config = _dense_config()
    config.model_config.enforce_eager = False
    compilation = config.compilation_config = CompilationConfig()
    setattr(compilation, field, value)
    before = (compilation.mode, compilation.cudagraph_mode)
    with pytest.raises(ValueError, match="Qwen3.5.*compilation_config"):
        AscendPlatform.apply_config_platform_defaults(config)
    assert (compilation.mode, compilation.cudagraph_mode) == before


def test_gdn_state_does_not_resize_kv_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm.platforms.interface import Platform

    def align_pages(config: SimpleNamespace) -> None:
        config.cache_config.block_size = 1152

    monkeypatch.setattr(Platform, "update_block_size_for_backend", staticmethod(align_pages))
    config = _dense_config()
    config.cache_config.block_size = 128
    AscendPlatform.update_block_size_for_backend(config)
    assert config.cache_config.block_size == 128
    config.model_config.hf_config.model_type = "qwen3_moe"
    AscendPlatform.update_block_size_for_backend(config)
    assert config.cache_config.block_size == 1152


def test_single_prompt_admission() -> None:
    config = _dense_config()
    config.model_config.multimodal_config = MultiModalConfig(language_model_only=True)
    validate_gr_execution_config(config)
    platform = AscendGRPlatform()
    platform.check_and_update_gr_config(config)
    with pytest.raises(GRDeviceRequestError, match="one prompt"):
        platform.validate_gr_request(config, SimpleNamespace(items=(object(), object())))
    gr = GRConfig.from_vllm_config(config)
    replace(gr, deployment=DeploymentOptions(beam_batch_sizes=(2, 4))).write_to_vllm_config(config)
    with pytest.raises(ValueError, match="beam_batch_sizes"):
        platform.check_and_update_gr_config(config)


@pytest.mark.parametrize(  # type: ignore[misc]
    ("section", "name", "value", "error"),
    [
        ("device_config", "device_type", "cuda", "native Ascend"),
        ("parallel_config", "worker_cls", "other.Worker", "native Ascend"),
        ("model_config", "dtype", torch.float16, "BF16 execution"),
        ("model_config", "quantization", "awq", "quantization"),
        ("model_config", "is_encoder_decoder", True, "Unsupported hybrid Beam"),
        ("scheduler_config", "max_num_seqs", 2, "max_num_seqs"),
        ("scheduler_config", "enable_chunked_prefill", True, "enable_chunked_prefill"),
        ("cache_config", "enable_prefix_caching", True, "enable_prefix_caching"),
    ],
)
def test_incompatible_execution(section: str, name: str, value: object, error: str) -> None:
    config = _dense_config()
    setattr(getattr(config, section), name, value)
    _assert_rejected(config, error)


def test_uniform_text_is_unchanged() -> None:
    config = _dense_config(wrapper=False)
    model = config.model_config
    model.hf_config = model.hf_text_config = SimpleNamespace(model_type="qwen3")
    model.is_hybrid = False
    model.enforce_eager = False
    config.cache_config.enable_prefix_caching = True
    config.scheduler_config.max_num_seqs = 4
    validate_gr_execution_config(config)


def test_ascend_decode_backends_by_head_size() -> None:
    from vllm_gr.platforms.npu.attention import AscendAttentionBackend, AscendAttentionImpl

    modes = {128: "xllm", 256: "fia"}
    assert set(AscendAttentionBackend.get_supported_head_sizes()) == set(modes)
    for dim, mode in modes.items():
        assert AscendAttentionImpl(4, dim, dim**-0.5, 2).decode_mode == mode
    with pytest.raises(ValueError, match="head size"):
        AscendAttentionImpl(4, 192, 192**-0.5, 2)


@pytest.mark.parametrize("worker_decision", [None, True, False])  # type: ignore[misc]
def test_qwen35_worker_decision(worker_decision: bool | None) -> None:
    config = _dense_config()
    platform = AscendGRPlatform()
    settings: dict[str, object] = {
        "beam_width": [4],
        "candidate_width": [4],
        "max_decode_steps": 1,
        "beam_batch_sizes": [1],
    }
    if worker_decision is not None:
        settings["worker_decision"] = worker_decision
    gr, _, _ = resolve_startup_config(
        {}, settings, worker_decision_default=platform.default_worker_decision
    )
    gr.write_to_vllm_config(config)
    if worker_decision is False:
        with pytest.raises(ValueError, match="gr.worker_decision=True"):
            platform.check_and_update_gr_config(config)
    else:
        platform.check_and_update_gr_config(config)
        assert GRConfig.from_vllm_config(config).beam_worker_decision is True


def test_qwen35_user_kv_is_rejected() -> None:
    config = _dense_config()
    gr = GRConfig.from_vllm_config(config)
    user_kv = UserKVConfig(enabled=True, namespace="test", max_users=1, max_blocks=1)
    replace(gr, user_kv=user_kv).write_to_vllm_config(config)
    with pytest.raises(ValueError, match="user_kv"):
        AscendGRPlatform().check_and_update_gr_config(config)


@pytest.mark.parametrize(  # type: ignore[misc]
    "name",
    [
        "tensor_parallel_size",
        "pipeline_parallel_size",
        "data_parallel_size",
        "decode_context_parallel_size",
        "prefill_context_parallel_size",
        "enable_expert_parallel",
    ],
)
def test_qwen35_rejects_parallel_execution(name: str) -> None:
    config = _dense_config()
    if name == "enable_expert_parallel":
        config.parallel_config.enable_expert_parallel = True
    else:
        setattr(config.parallel_config, name, 2)
        _assert_rejected(config, "TP/PP/DP/DCP/PCP=1")
    with pytest.raises(ValueError, match="single-rank"):
        require_single_rank(config.parallel_config)


def test_qwen35_requires_eager_without_a_graph_plan() -> None:
    config = _dense_config()
    gr = GRConfig.from_vllm_config(config)
    replace(gr, beam_graph_enabled=False).write_to_vllm_config(config)
    config.model_config.enforce_eager = False
    with pytest.raises(ValueError, match="enforce_eager=True"):
        AscendGRPlatform().check_and_update_gr_config(config)


@pytest.mark.parametrize(  # type: ignore[misc]
    "widths,candidates",
    [(None, None), ((4, 16, 8), (4, 4, 4)), ((20, 8, 16), (20, 4, 4))],
)
def test_qwen35_eager_request(
    widths: tuple[int, ...] | None, candidates: tuple[int, ...] | None
) -> None:
    config = _dense_config()
    gr = GRConfig.from_vllm_config(config)
    if widths:
        gr = GRConfig(
            beam_max_decode_steps=len(widths),
            deployment=DeploymentOptions(
                beam_batch_sizes=(1,), beam_width=widths, candidate_width=candidates
            ),
        )
        gr.write_to_vllm_config(config)
    platform = AscendGRPlatform()
    platform.check_and_update_gr_config(config)
    params = SimpleNamespace(
        beam_width=gr.beam_max_width,
        temperature=1.0,
        dynamic_beam_widths=widths,
        per_parent_beam_widths=candidates,
        candidate_width=None if candidates else gr.beam_max_width,
        max_tokens=gr.beam_max_decode_steps,
    )
    request = SimpleNamespace(items=(object(),), beam_params=params)
    platform.validate_gr_request(config, request)


def test_dense_08b_state_and_graph_budgets() -> None:
    from vllm_gr.platforms.npu.beam_runner import AscendBeamExecution

    config = _dense_config(graph=True)
    gr = GRConfig.from_vllm_config(config)
    runner = SimpleNamespace(vllm_config=config, model=SimpleNamespace(delta_decode=None))
    execution = AscendBeamExecution(runner, gr, {})
    # Six GQA layers, two Decode slots and 18 BF16 convolution/SSM histories.
    kv = 6 * 2 * 2 * 2 * 256 * 2
    state = 18 * (3 * 6144 + 16 * 128 * 128) * 2
    assert execution.suffix_memory_bytes() == 2 * 128 * (kv + state)
    runner.model.delta_decode = object()
    # Each prompt matrix is shared. K, the FP32 update and decay are per parent.
    record = 16 * 128 * 128 * 2 + 128 * (2048 * 2 + (2048 + 16) * 4)
    history = (18 + 1) * 128 * 3 * 6144 * 2
    assert execution.suffix_memory_bytes() == 2 * 128 * kv + 18 * record + history
    runner.graph_manager = SimpleNamespace(owns_gdn_state=True, input_widths=(16, 32))
    assert execution.suffix_memory_bytes() == 32 * kv


def _graph_plan(
    widths: tuple[int, ...], candidates: tuple[int, ...], bucket: int = 128
) -> GRConfig:
    return GRConfig(
        beam_graph_enabled=True,
        beam_max_decode_steps=3,
        deployment=DeploymentOptions(
            beam_batch_sizes=(1,),
            beam_width=widths,
            candidate_width=candidates,
            prefill_graph_enabled=True,
            prefill_token_buckets=(bucket,),
        ),
    )


def _request(length: int = 10240, width: int = 128) -> SimpleNamespace:
    from vllm_gr.entrypoints.beam_search.input_processor import _prepare_prompt

    req = SimpleNamespace(prompt_token_ids=[1] * (length - 1), prompt_embeds=None)
    _prepare_prompt(req, 2)
    return SimpleNamespace(
        items=(SimpleNamespace(request=req),),
        beam_params=SimpleNamespace(
            beam_width=width,
            temperature=1.0,
            dynamic_beam_widths=(width,) * 3,
            per_parent_beam_widths=(width,) * 3,
            candidate_width=width,
            max_tokens=3,
        ),
    )


def test_qwen35_graph_scheduler_budget() -> None:
    platform = AscendGRPlatform()
    config = _dense_config(graph=True)
    config.scheduler_config.max_num_scheduled_tokens = 10239
    with pytest.raises(ValueError, match="max_num_scheduled_tokens"):
        platform.check_and_update_gr_config(config)
    config.scheduler_config.max_num_scheduled_tokens = 10240
    platform.check_and_update_gr_config(config)


@pytest.mark.parametrize(  # type: ignore[misc]
    "key,value,error",
    [
        ("max_tokens", 2, "generation stages"),
        ("beam_width", 64, "captured Beam schedule"),
        ("per_parent_beam_widths", (128, 64, 64), "captured Beam schedule"),
        ("dynamic_beam_widths", (128, 64, 128), "captured Beam schedule"),
    ],
)
def test_qwen35_rejects_uncaptured_request(key: str, value: object, error: str) -> None:
    request = _request()
    setattr(request.beam_params, key, value)
    with pytest.raises(GRDeviceRequestError, match=error):
        AscendGRPlatform().validate_gr_request(_dense_config(graph=True), request)


@pytest.mark.parametrize(  # type: ignore[misc]
    "key,value,error",
    [
        ("beam_batch_sizes", (1, 2), "beam_batch_sizes"),
        ("prefill_token_buckets", (128, 10240), "exact TND"),
        ("prefill_kv_bound", 10240, "exact TND"),
        ("npu_bsnd_capture_specs", "10240:1", "exact TND"),
        ("prefill_graph_enabled", False, "both Prefill and Beam"),
    ],
)
def test_qwen35_rejects_unsupported_graph_plan(key: str, value: object, error: str) -> None:
    config = _dense_config(graph=True)
    gr = GRConfig.from_vllm_config(config)
    deployment = replace(gr.deployment, **{key: value})
    replace(gr, deployment=deployment).write_to_vllm_config(config)
    with pytest.raises(ValueError, match=error):
        AscendGRPlatform().check_and_update_gr_config(config)
