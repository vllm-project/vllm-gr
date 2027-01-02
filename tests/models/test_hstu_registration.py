# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

# mypy: disable-error-code="attr-defined,no-untyped-def,no-any-return,misc,arg-type,var-annotated,union-attr,return-value,func-returns-value,no-untyped-call,operator,index,valid-type,no-redef,has-type,type-arg"
"""Registration of HSTU configs/models through the public vLLM APIs."""

import sys
import types
from types import SimpleNamespace

import pytest

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_register_ranking_gr_models_registers_configs_and_models(monkeypatch):
    pytest.importorskip("transformers")
    pytest.importorskip("vllm.model_executor.models")
    from transformers import AutoConfig
    from vllm.model_executor.models import ModelRegistry

    from vllm_gr.models import registry

    config_calls = []
    model_calls = []
    supported = set()

    def record_config(model_type, config_cls, exist_ok=False):
        config_calls.append((model_type, config_cls, exist_ok))

    def register_model(architecture, model_path):
        model_calls.append((architecture, model_path))
        supported.add(architecture)

    monkeypatch.setattr(AutoConfig, "register", record_config)
    monkeypatch.setattr(ModelRegistry, "get_supported_archs", lambda: set(supported))
    monkeypatch.setattr(ModelRegistry, "register_model", register_model)

    registry.register_ranking_gr_models()
    registry.register_ranking_gr_models()

    expected_configs = {
        model_type: registration.config_cls
        for model_type, registration in registry.MODEL_REGISTRY.items()
    }
    assert {(model_type, config_cls) for model_type, config_cls, _ in config_calls} == set(
        expected_configs.items()
    )
    assert all(exist_ok for _, _, exist_ok in config_calls)

    expected_models = {
        architecture: model_path
        for registration in registry.MODEL_REGISTRY.values()
        for architecture, model_path in registration.architectures.items()
    }
    assert dict(model_calls) == expected_models
    assert len(model_calls) == len(expected_models)


def test_plugin_initialization_registers_ranking_models(monkeypatch):
    from vllm_gr import plugin

    calls = []

    class UnsupportedBackendError(Exception):
        pass

    startup = types.ModuleType("vllm_gr.engine.startup")
    startup.configure_model_runner_default = lambda: calls.append("defaults")
    registry = types.ModuleType("vllm_gr.models.registry")
    registry.register_ranking_gr_models = lambda: calls.append("register")
    platforms = types.ModuleType("vllm_gr.platforms")
    platforms.__path__ = []
    platforms.get_current_gr_platform = lambda: SimpleNamespace(
        check_environment=lambda: calls.append("environment")
    )
    errors = types.ModuleType("vllm_gr.platforms.errors")
    errors.UnsupportedBackendError = UnsupportedBackendError
    patch = types.ModuleType("vllm_gr.patch")
    patch.re_apply_patches = lambda *, integration: calls.append("patches") or 0
    patch.get_last_beam_patch_report = lambda: None

    modules = {
        "vllm_gr.engine.startup": startup,
        "vllm_gr.models.registry": registry,
        "vllm_gr.platforms": platforms,
        "vllm_gr.platforms.errors": errors,
        "vllm_gr.patch": patch,
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    state = plugin.initialize_runtime()
    assert state == {"patch_count": 0, "patches": {}}
    # #1144 registers ranking models before the environment check. Attention
    # hooks are added by the engine integration (#1146), not this branch.
    assert calls == ["defaults", "register", "environment", "patches"]
