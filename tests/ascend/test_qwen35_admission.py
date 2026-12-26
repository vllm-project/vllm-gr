# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host admission checks for the single-prompt Qwen3.5 MoE Beam path."""

from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest
import torch

from vllm_gr.config.execution import validate_gr_execution_config
from vllm_gr.config.models import DeploymentOptions, GRConfig, UserKVConfig
from vllm_gr.models import is_qwen35_moe_text, model_features
from vllm_gr.platforms.errors import GRDeviceRequestError

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


@pytest.fixture(autouse=True)  # type: ignore[misc]
def _native_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.platforms.npu.gr_platform import AscendGRPlatform

    monkeypatch.setattr("vllm_gr.platforms.get_current_gr_platform", AscendGRPlatform)


def test_qwen35_registers_moe_without_qwen3_qkv_fusion() -> None:
    features = model_features("qwen3_5_moe")
    assert features.unquantized_moe
    assert not features.fused_qkv
    assert not features.preserve_bf16_rounding
    assert not any(model_features("qwen3_5_moe_text"))


def _config(*, sizes: tuple[int, ...] = (1,)) -> SimpleNamespace:
    from vllm.config.multimodal import MultiModalConfig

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
            hf_config=SimpleNamespace(model_type="qwen3_5_moe"),
            hf_text_config=SimpleNamespace(
                model_type="qwen3_5_moe_text", num_key_value_heads=2, head_dim=256
            ),
            is_hybrid=True,
            is_multimodal_model=True,
            multimodal_config=MultiModalConfig(limit_per_prompt={"image": 0, "video": 0}),
            enforce_eager=True,
            dtype=torch.bfloat16,
        ),
    )
    GRConfig(
        beam_max_width=128, deployment=DeploymentOptions(beam_batch_sizes=sizes)
    ).write_to_vllm_config(config)
    return config


@pytest.mark.parametrize("soc", [220, 225, 260])  # type: ignore[misc]
def test_runner_registers_the_checkpoint_type(monkeypatch: pytest.MonkeyPatch, soc: int) -> None:
    from vllm_gr.platforms.npu import ops
    from vllm_gr.platforms.npu.model_runner import AscendModelRunner

    config = _config()
    config.model_config.quantization = None
    config.load_config = SimpleNamespace(device=None)
    runner = AscendModelRunner(config, torch.device("cpu"))
    registered: list[str] = []

    def register(model_type: str) -> None:
        registered.append(model_type)
        raise RuntimeError("stop before weight loading")

    monkeypatch.setattr(torch, "npu", SimpleNamespace(get_soc_version=lambda: soc), raising=False)
    monkeypatch.setattr(ops, "register_model_ops", register)
    if soc != 260:
        with pytest.raises(NotImplementedError, match="CausalConv1d.*Atlas A2"):
            runner.load_model()
        assert not registered
        return
    config.cache_config.mamba_ssm_cache_dtype = "float32"
    with pytest.raises(ValueError, match="mamba_ssm_cache_dtype"):
        runner.load_model()
    assert not registered
    config.cache_config.mamba_ssm_cache_dtype = "bfloat16"
    with pytest.raises(RuntimeError, match="stop before weight loading"):
        runner.load_model()
    assert registered == ["qwen3_5_moe"]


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

    config = _config()
    config.model_config.hf_text_config.mamba_ssm_dtype = "float32"
    config.cache_config.mamba_cache_dtype = conv
    config.cache_config.mamba_ssm_cache_dtype = ssm
    Qwen3_5ForConditionalGenerationConfig.verify_and_update_config(config)
    resolved = "float32" if ssm == "auto" else ssm
    assert config.cache_config.mamba_ssm_cache_dtype == resolved
    if accepted:
        validate_gr_execution_config(config)
    else:
        with pytest.raises(ValueError, match="mamba_cache_dtype.*mamba_ssm_cache_dtype"):
            validate_gr_execution_config(config)
    assert config.cache_config.mamba_ssm_cache_dtype == resolved


def test_hybrid_admission_uses_published_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.platforms.npu.gr_platform import AscendGRPlatform

    config = _config()
    limits = asdict(AscendGRPlatform().get_beam_limits(config))
    config.additional_config["vllm_gr_limits"] = limits
    monkeypatch.setattr("vllm_gr.platforms.get_current_gr_platform", lambda: pytest.fail("probe"))
    validate_gr_execution_config(config)
    del limits["supports_hybrid_decoder"]
    with pytest.raises(ValueError, match="uniform text decoder"):
        validate_gr_execution_config(config)
    limits["supports_hybrid_decoder"] = "true"
    with pytest.raises(ValueError, match="admission capabilities"):
        validate_gr_execution_config(config)


@pytest.mark.parametrize("eager", [True, False])  # type: ignore[misc]
def test_qwen35_uses_native_graph_defaults(eager: bool) -> None:
    from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode

    from vllm_gr.platforms.npu.platform import AscendPlatform

    config = _config() if eager else _graph_config()
    config.compilation_config = CompilationConfig()
    AscendPlatform.apply_config_platform_defaults(config)
    assert config.compilation_config.mode == CompilationMode.NONE
    assert config.compilation_config.cudagraph_mode == CUDAGraphMode.NONE
    assert config.model_config.enforce_eager is eager

    # Explicit NONE remains valid, including on repeated platform setup.
    AscendPlatform.apply_config_platform_defaults(config)
    assert config.compilation_config.mode == CompilationMode.NONE
    assert config.compilation_config.cudagraph_mode == CUDAGraphMode.NONE

    config.model_config.hf_config.model_type = "qwen3_moe"
    config.compilation_config = CompilationConfig()
    AscendPlatform.apply_config_platform_defaults(config)
    expected_mode = CompilationMode.NONE if eager else CompilationMode.VLLM_COMPILE
    expected_graph = CUDAGraphMode.NONE if eager else CUDAGraphMode.PIECEWISE
    assert config.compilation_config.mode == expected_mode
    assert config.compilation_config.cudagraph_mode == expected_graph


@pytest.mark.parametrize("field", ["mode", "cudagraph_mode"])  # type: ignore[misc]
def test_qwen35_rejects_explicit_compilation(field: str) -> None:
    from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode

    from vllm_gr.platforms.npu.platform import AscendPlatform

    config = _graph_config()
    compilation = config.compilation_config = CompilationConfig()
    if field == "mode":
        compilation.mode = CompilationMode.VLLM_COMPILE
    else:
        compilation.cudagraph_mode = CUDAGraphMode.PIECEWISE
    before = (compilation.mode, compilation.cudagraph_mode)
    with pytest.raises(ValueError, match="Qwen3.5.*compilation_config"):
        AscendPlatform.apply_config_platform_defaults(config)
    assert (compilation.mode, compilation.cudagraph_mode) == before


def test_gdn_state_does_not_resize_kv_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm.platforms.interface import Platform

    from vllm_gr.platforms.npu.platform import AscendPlatform

    def align_pages(config: SimpleNamespace) -> None:
        config.cache_config.block_size = 1152

    monkeypatch.setattr(Platform, "update_block_size_for_backend", staticmethod(align_pages))
    config = _config()
    config.cache_config.block_size = 128
    AscendPlatform.update_block_size_for_backend(config)
    assert config.cache_config.block_size == 128
    config.model_config.hf_config.model_type = "qwen3_moe"
    AscendPlatform.update_block_size_for_backend(config)
    assert config.cache_config.block_size == 1152


def test_text_only_wrapper_uses_decoder_kv_geometry() -> None:
    from vllm_gr.platforms.npu.gr_platform import AscendGRPlatform

    config = _config()
    validate_gr_execution_config(config)
    platform = AscendGRPlatform()
    platform.check_and_update_gr_config(config)
    limits = platform.get_beam_limits(config)
    assert (limits.local_kv_heads, limits.head_size) == (2, 256)
    with pytest.raises(GRDeviceRequestError, match="one prompt"):
        platform.validate_gr_request(config, SimpleNamespace(items=(object(), object())))
    with pytest.raises(ValueError, match="beam_batch_sizes"):
        platform.check_and_update_gr_config(_config(sizes=(2, 4)))


def test_language_only_wrapper_and_unsupported_bare_text_checkpoint() -> None:
    from vllm.config.multimodal import MultiModalConfig

    config = _config()
    model = config.model_config
    model.multimodal_config = MultiModalConfig(language_model_only=True)
    validate_gr_execution_config(config)
    model.hf_config = model.hf_text_config
    model.multimodal_config = None
    model.is_multimodal_model = False
    with pytest.raises(ValueError, match="uniform text decoder"):
        validate_gr_execution_config(config)


@pytest.mark.parametrize(  # type: ignore[misc]
    ("section", "name", "value", "error"),
    [
        ("device_config", "device_type", "cuda", "native Ascend"),
        ("parallel_config", "worker_cls", "other.Worker", "native Ascend"),
        ("model_config", "dtype", torch.float16, "BF16 execution"),
        ("model_config", "quantization", "awq", "quantization"),
        ("model_config", "is_encoder_decoder", True, "uniform text decoder"),
        ("scheduler_config", "max_num_seqs", 2, "max_num_seqs"),
        ("scheduler_config", "enable_chunked_prefill", True, "enable_chunked_prefill"),
        ("cache_config", "enable_prefix_caching", True, "enable_prefix_caching"),
    ],
)
def test_incompatible_execution(section: str, name: str, value: object, error: str) -> None:
    config = _config()
    setattr(getattr(config, section), name, value)
    with pytest.raises(ValueError, match=error):
        validate_gr_execution_config(config)


@pytest.mark.parametrize(  # type: ignore[misc]
    "media", [{"image": 0}, {"video": 0}, {"image": 1, "video": 0}]
)
def test_media_or_precomputed_embeddings_are_rejected(media: dict[str, int]) -> None:
    from vllm.config.multimodal import MultiModalConfig

    config = _config()
    config.model_config.multimodal_config = MultiModalConfig(limit_per_prompt=media)
    with pytest.raises(ValueError, match="uniform text decoder"):
        validate_gr_execution_config(config)
    config.model_config.multimodal_config = MultiModalConfig(
        language_model_only=True, enable_mm_embeds=True
    )
    with pytest.raises(ValueError, match="uniform text decoder"):
        validate_gr_execution_config(config)


def test_other_hybrids_stay_excluded_and_uniform_text_is_unchanged() -> None:
    config = _config()
    model = config.model_config
    model.hf_config = model.hf_text_config = SimpleNamespace(model_type="qwen3_5_text")
    model.multimodal_config = None
    model.is_multimodal_model = False
    assert not is_qwen35_moe_text(model)
    with pytest.raises(ValueError, match="uniform text decoder"):
        validate_gr_execution_config(config)
    model.hf_config = model.hf_text_config = SimpleNamespace(model_type="qwen3")
    model.is_hybrid = False
    model.enforce_eager = False
    config.cache_config.enable_prefix_caching = True
    config.scheduler_config.max_num_seqs = 4
    validate_gr_execution_config(config)


def _graph_config(*, width: int = 128, bucket: int = 10240) -> SimpleNamespace:
    config = _config()
    config.model_config.enforce_eager = False
    config.model_config.max_model_len = bucket + 8
    GRConfig(
        beam_graph_enabled=True,
        beam_max_decode_steps=3,
        deployment=DeploymentOptions(
            beam_batch_sizes=(1,),
            beam_width=(width,) * 3,
            candidate_width=(width,) * 3,
            prefill_graph_enabled=True,
            prefill_token_buckets=(bucket,),
        ),
    ).write_to_vllm_config(config)
    return config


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


@pytest.mark.parametrize("width,bucket", [(128, 10240), (64, 1024)])  # type: ignore[misc]
def test_qwen35_graph_admission(width: int, bucket: int) -> None:
    from vllm_gr.platforms.npu.gr_platform import AscendGRPlatform

    config = _graph_config(width=width, bucket=bucket)
    validate_gr_execution_config(config)
    platform = AscendGRPlatform()
    platform.check_and_update_gr_config(config)
    platform.validate_gr_request(config, _request(bucket, width))
    for invalid in (bucket - 1, bucket + 1):
        with pytest.raises(GRDeviceRequestError, match=f"exactly {bucket}"):
            platform.validate_gr_request(config, _request(invalid, width))


@pytest.mark.parametrize(  # type: ignore[misc]
    "key,value,error",
    [
        ("max_tokens", 2, "generation stages"),
        ("beam_width", 64, "fixed Beam width"),
        ("dynamic_beam_widths", (128, 64, 128), "fixed Beam width"),
    ],
)
def test_qwen35_rejects_uncaptured_request(key: str, value: object, error: str) -> None:
    from vllm_gr.platforms.npu.gr_platform import AscendGRPlatform

    request = _request()
    setattr(request.beam_params, key, value)
    with pytest.raises(GRDeviceRequestError, match=error):
        AscendGRPlatform().validate_gr_request(_graph_config(), request)


@pytest.mark.parametrize(  # type: ignore[misc]
    "key,value,error",
    [
        ("beam_batch_sizes", (1, 2), "beam_batch_sizes"),
        ("prefill_token_buckets", (128, 10240), "exact TND"),
        ("prefill_kv_bound", 10240, "exact TND"),
        ("npu_bsnd_capture_specs", "10240:1", "exact TND"),
        ("prefill_graph_enabled", False, "both Prefill and Beam"),
        ("beam_width", (128, 64, 128), "fixed Beam width"),
    ],
)
def test_qwen35_rejects_unsupported_graph_plan(key: str, value: object, error: str) -> None:
    from vllm_gr.platforms.npu.gr_platform import AscendGRPlatform

    config = _graph_config()
    gr = GRConfig.from_vllm_config(config)
    deployment = replace(gr.deployment, **{key: value})
    replace(gr, deployment=deployment).write_to_vllm_config(config)
    with pytest.raises(ValueError, match=error):
        AscendGRPlatform().check_and_update_gr_config(config)


def test_qwen35_user_kv_is_rejected() -> None:
    from vllm_gr.platforms.npu.gr_platform import AscendGRPlatform

    config = _graph_config()
    gr = GRConfig.from_vllm_config(config)
    user_kv = UserKVConfig(enabled=True, namespace="test", max_users=1, max_blocks=1)
    replace(gr, user_kv=user_kv).write_to_vllm_config(config)
    with pytest.raises(ValueError, match="user_kv"):
        AscendGRPlatform().check_and_update_gr_config(config)


@pytest.mark.parametrize(  # type: ignore[misc]
    "name,size",
    [
        ("tensor_parallel_size", 2),
        ("tensor_parallel_size", 4),
        ("pipeline_parallel_size", 2),
        ("data_parallel_size", 2),
        ("decode_context_parallel_size", 2),
        ("prefill_context_parallel_size", 2),
    ],
)
def test_qwen35_rejects_parallel_execution(name: str, size: int) -> None:
    from vllm_gr.platforms.npu.platform import require_single_rank

    config = _graph_config()
    setattr(config.parallel_config, name, size)
    with pytest.raises(ValueError, match="TP/PP/DP/DCP/PCP=1"):
        validate_gr_execution_config(config)
    with pytest.raises(ValueError, match="single-rank"):
        require_single_rank(config.parallel_config)


def test_qwen35_rejects_expert_parallelism() -> None:
    from vllm_gr.platforms.npu.platform import require_single_rank

    config = _graph_config()
    config.parallel_config.enable_expert_parallel = True
    with pytest.raises(ValueError, match="single-rank"):
        require_single_rank(config.parallel_config)
