# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Exercise Qwen3.5 prefill admission before any worker or cache allocation."""

from types import SimpleNamespace

import pytest

from vllm_gr.config.execution import validate_gr_execution_config
from vllm_gr.config.parser import resolve_startup_config
from vllm_gr.models.qwen3_5 import is_qwen35_hybrid

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def _config(monkeypatch: pytest.MonkeyPatch, **overrides: object) -> SimpleNamespace:
    monkeypatch.setattr(
        "vllm_gr.platforms.get_current_gr_platform", lambda: SimpleNamespace(backend_id="cuda")
    )
    text = SimpleNamespace(
        model_type="qwen3_5_text",
        num_hidden_layers=24,
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 6,
        hidden_size=1024,
        intermediate_size=3584,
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
        device_config=SimpleNamespace(device_type="cuda"),
        scheduler_config=SimpleNamespace(
            async_scheduling=True, disable_hybrid_kv_cache_manager=False
        ),
        model_config=SimpleNamespace(
            is_hybrid=True,
            architecture="Qwen3_5ForConditionalGeneration",
            is_multimodal_model=True,
            multimodal_config=SimpleNamespace(language_model_only=True),
            hf_text_config=text,
            enforce_eager=True,
            dtype="torch.bfloat16",
        ),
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
            **overrides,
        },
    )
    gr.write_to_vllm_config(config)
    return config


def test_qwen35_text_and_language_only_wrapper(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config(monkeypatch)
    validate_gr_execution_config(config)
    model = config.model_config
    model.architecture = "Qwen3_5ForCausalLM"
    model.is_multimodal_model = False
    model.multimodal_config = None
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
        ("hidden_size", 2048),
        ("num_key_value_heads", 4),
        ("linear_num_value_heads", 32),
        ("layer_types", (["full_attention"] + ["linear_attention"] * 3) * 6),
    ],
)
def test_reject_other_hybrids(monkeypatch: pytest.MonkeyPatch, field: str, value: object) -> None:
    config = _config(monkeypatch)
    setattr(config.model_config.hf_text_config, field, value)
    assert not is_qwen35_hybrid(config)
    with pytest.raises(ValueError, match="uniform text decoder"):
        validate_gr_execution_config(config)


def test_reject_vision_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config(monkeypatch)
    config.model_config.multimodal_config.language_model_only = False
    with pytest.raises(ValueError, match="uniform text decoder"):
        validate_gr_execution_config(config)


@pytest.mark.parametrize(  # type: ignore[misc]
    ("section", "field", "value", "error"),
    [
        ("device_config", "device_type", "cpu", "CUDA V2"),
        ("scheduler_config", "async_scheduling", False, "async_scheduling"),
        ("scheduler_config", "enable_chunked_prefill", True, "chunked_prefill"),
        ("scheduler_config", "disable_hybrid_kv_cache_manager", True, "hybrid KV"),
        ("model_config", "enforce_eager", False, "enforce_eager"),
        ("model_config", "dtype", "torch.float16", "BF16"),
        ("model_config", "quantization", "fp8", "quantization"),
        ("cache_config", "cache_dtype", "fp8", "BF16"),
        ("cache_config", "mamba_cache_dtype", "float16", "BF16"),
        ("cache_config", "mamba_ssm_cache_dtype", "bfloat16", "FP32 SSM"),
        ("cache_config", "use_replayssm", True, "ReplaySSM"),
        ("cache_config", "enable_prefix_caching", True, "prefix caching"),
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
        ("beam_batch_sizes", [1, 2], "beam_batch_sizes"),
        ("beam_graph_enabled", True, "graphs"),
        ("prefill_graph_enabled", True, "graphs"),
        ("dense_prefill", "fa2", "dense prefill"),
        ("prefix_policy", "auto", "prefix caching"),
    ],
)
def test_reject_unsupported_deployment(
    monkeypatch: pytest.MonkeyPatch, field: str, value: object, error: str
) -> None:
    config = _config(monkeypatch, **{field: value})
    with pytest.raises(ValueError, match=error):
        validate_gr_execution_config(config)
