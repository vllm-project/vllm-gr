# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

# mypy: disable-error-code="attr-defined,no-untyped-def,no-any-return,misc,arg-type,var-annotated,union-attr,return-value,func-returns-value,no-untyped-call,operator,index,valid-type,no-redef,has-type,type-arg"
"""Local model detection, engine defaults and scheduler selection for dense ranking."""

import json
import sys
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler

from vllm_gr import platforms, plugin
from vllm_gr.config import (
    GRAttentionBackend,
    GRConfig,
    gr_config_from_mapping,
    gr_config_to_mapping,
    load_gr_config,
    scheduler,
)
from vllm_gr.config.parser import GR_CONFIG_KEY
from vllm_gr.engine import arg_utils
from vllm_gr.models import registry
from vllm_gr.v1.core import sched
from vllm_gr.v1.core.sched.ranking_scheduler import (
    AsyncRankingScheduler,
    RankingScheduler,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def _config(ranking=True, *, scheduler_cls=AsyncScheduler):
    hf_config = NS(
        model_type="hstu" if ranking else "other",
        architectures=["HSTUForCausalLM" if ranking else "OtherForCausalLM"],
    )
    return NS(
        model_config=NS(hf_config=hf_config, runner_type="auto", max_logprobs=20, max_model_len=64),
        cache_config=NS(enable_prefix_caching=False),
        scheduler_config=NS(
            enable_chunked_prefill=False,
            max_num_batched_tokens=64,
            async_scheduling=issubclass(scheduler_cls, AsyncScheduler),
            scheduler_cls=scheduler_cls,
            get_scheduler_cls=lambda: scheduler_cls,
        ),
        additional_config={},
    )


def _native_config(ranking=True):
    config = _config(ranking)
    config.scheduler_config.enable_chunked_prefill = True
    config.cache_config.enable_prefix_caching = True
    return config


@pytest.fixture
def platform(monkeypatch):
    platform = NS(
        requires_beam_only=False,
        requires_custom_beam_attention=False,
        get_gr_worker_cls=Mock(return_value="tests.FakeWorker"),
        configure_ranking_model=Mock(),
        check_and_update_gr_config=Mock(),
    )
    monkeypatch.setattr(arg_utils, "get_current_gr_platform", Mock(return_value=platform))
    return platform


def test_environment_failure_prevents_ranking_registration_and_hooks(monkeypatch):
    integration = NS(
        default_use_v2_model_runner=None,
        check_environment=Mock(side_effect=RuntimeError("unsupported runtime")),
        install_ranking_attention_hooks=Mock(),
    )
    register = Mock()
    monkeypatch.setattr(platforms, "get_current_gr_platform", Mock(return_value=integration))
    monkeypatch.setattr(registry, "register_ranking_gr_models", register)

    with pytest.raises(RuntimeError, match="unsupported runtime"):
        plugin.initialize_runtime()
    register.assert_not_called()
    integration.install_ranking_attention_hooks.assert_not_called()


def test_plugin_initialization_installs_ranking_hooks_in_order(monkeypatch):
    from vllm_gr import patch as patch_module
    from vllm_gr.engine import startup

    calls = []
    integration = NS(
        check_environment=lambda: calls.append("environment"),
        install_ranking_attention_hooks=lambda: calls.append("hooks"),
    )
    monkeypatch.setattr(platforms, "get_current_gr_platform", lambda: integration)
    monkeypatch.setattr(startup, "configure_model_runner_default", lambda: calls.append("defaults"))
    monkeypatch.setattr(registry, "register_ranking_gr_models", lambda: calls.append("register"))
    monkeypatch.setattr(
        patch_module, "re_apply_patches", lambda *, integration: calls.append("patches") or 0
    )
    monkeypatch.setattr(patch_module, "get_last_beam_patch_report", lambda: None)

    state = plugin.initialize_runtime()
    assert state == {"patch_count": 0, "patches": {}}
    assert calls == ["defaults", "environment", "register", "hooks", "patches"]


def test_local_detection(tmp_path):
    path = tmp_path / "config.json"
    for item in (None, "", str(tmp_path), tmp_path):
        assert not arg_utils._ranking_model_requested(item)
    for data, expected in [
        ("{", False),
        ("[]", False),
        ('{"model_type":"hstu"}', False),
        ('{"architectures":["OtherForCausalLM","HSTUForCausalLM"]}', False),
        ('{"architectures":["HSTUForCausalLM"]}', True),
    ]:
        path.write_text(data, encoding="utf-8")
        assert arg_utils._ranking_model_requested(str(tmp_path)) is expected


def _assert_ranking_defaults(config):
    assert config.scheduler_config.enable_chunked_prefill is False
    assert config.cache_config.enable_prefix_caching is False
    assert config.model_config.runner_type == "generate"
    assert config.model_config.max_logprobs == 1


def test_ranking_defaults(platform):
    config = _native_config()
    assert arg_utils._apply_ranking_model_defaults(config) is True
    _assert_ranking_defaults(config)
    platform.configure_ranking_model.assert_called_once_with(config)


def test_ranking_rejects_beam_only_platform(platform):
    platform.requires_beam_only = True
    with pytest.raises(ValueError, match="Beam-only platform"):
        arg_utils._apply_ranking_model_defaults(_config())
    platform.configure_ranking_model.assert_not_called()


def test_other_model_keeps_native_defaults(platform):
    config = _native_config(ranking=False)
    assert arg_utils._apply_ranking_model_defaults(config) is False
    assert config.scheduler_config.enable_chunked_prefill is True
    assert config.cache_config.enable_prefix_caching is True
    assert config.model_config.runner_type == "auto"
    assert config.model_config.max_logprobs == 20
    platform.configure_ranking_model.assert_not_called()


@pytest.mark.parametrize("budget", [64, 65])
def test_ranking_prefill_accepts_full_prompt_budget(budget):
    config = _config()
    config.scheduler_config.max_num_batched_tokens = budget
    scheduler._validate_ranking_prefill(config)


@pytest.mark.parametrize(
    ("owner", "flag"),
    [("scheduler_config", "enable_chunked_prefill"), ("cache_config", "enable_prefix_caching")],
)
@pytest.mark.parametrize("value", [True, None])
def test_ranking_prefill_requires_explicitly_disabled_flags(owner, flag, value):
    config = _config()
    setattr(getattr(config, owner), flag, value)
    with pytest.raises(ValueError, match=f"{flag}=False"):
        scheduler._validate_ranking_prefill(config)


@pytest.mark.parametrize("owner", ["config", "scheduler"])
def test_prefill_budget_uses_native_resolver(owner):
    config = _config()
    config.scheduler_config.max_num_batched_tokens = 63

    def resolve():
        config.scheduler_config.max_num_batched_tokens = config.model_config.max_model_len

    resolver = Mock(side_effect=resolve)
    target = config if owner == "config" else config.scheduler_config
    target.resolve_unchunked_prefill = resolver
    scheduler._validate_ranking_prefill(config)
    resolver.assert_called_once_with()


@pytest.mark.parametrize("with_resolver", [False, True])
def test_ranking_prefill_rejects_insufficient_budget(with_resolver):
    config = _config()
    config.scheduler_config.max_num_batched_tokens = 63
    if with_resolver:
        config.resolve_unchunked_prefill = Mock()
    with pytest.raises(ValueError, match="max_num_batched_tokens.*max_model_len"):
        scheduler._validate_ranking_prefill(config)
    if with_resolver:
        config.resolve_unchunked_prefill.assert_called_once_with()


@pytest.mark.parametrize("ranking", [True, False])
def test_create_engine_config_for_local_model(tmp_path, monkeypatch, platform, ranking):
    config = _native_config(ranking)
    (tmp_path / "config.json").write_text(
        json.dumps(vars(config.model_config.hf_config)), encoding="utf-8"
    )
    args = NS(
        model=str(tmp_path), worker_cls="auto", enable_chunked_prefill=True, additional_config={}
    )
    native_calls = []

    def create_native(native_args, usage_context, headless):
        native_calls.append((native_args.enable_chunked_prefill, native_args.worker_cls))
        return config

    select = Mock()
    monkeypatch.setattr(arg_utils, "origin_create_engine_config", create_native)
    monkeypatch.setattr(arg_utils, "select_gr_scheduler", select)

    result = arg_utils.create_engine_config(args)
    assert result is config
    assert args.worker_cls == "auto"
    if ranking:
        assert args.enable_chunked_prefill is False
        assert native_calls == [(False, "tests.FakeWorker")]
        _assert_ranking_defaults(result)
        platform.configure_ranking_model.assert_called_once_with(result)
        select.assert_called_once_with(result)
    else:
        assert native_calls == [(True, "auto")]
        platform.get_gr_worker_cls.assert_not_called()
        platform.configure_ranking_model.assert_not_called()
        select.assert_not_called()


@pytest.fixture
def beam_defaults():
    gr = replace(load_gr_config(), attention_backend=GRAttentionBackend.CUSTOM)
    assert gr.beam_max_width is not None
    return {
        GR_CONFIG_KEY: gr_config_to_mapping(gr),
        "vllm_gr_limits": {"max_width": gr.beam_max_width},
    }


def _assert_beam_disabled(config):
    gr = GRConfig.from_vllm_config(config)
    assert gr.beam_max_width is None
    assert gr.attention_backend is None
    assert config.additional_config[GR_CONFIG_KEY] == gr_config_to_mapping(GRConfig())
    assert "vllm_gr_limits" not in config.additional_config


@pytest.fixture(params=["beam-only", "user-kv"])
def incompatible_ranking_policy(request):
    if request.param == "beam-only":
        policy = {"beam_only": True, "beam_width": [4, 4, 4], "candidate_width": [4, 4, 4]}
        message = r"gr\.beam_only=True"
    else:
        policy = {
            "user_kv": {"enabled": True, "namespace": "test", "max_users": 1, "max_blocks": 4}
        }
        message = r"gr\.user_kv\.enabled=True"
    gr = gr_config_from_mapping({"gr": policy})
    return {GR_CONFIG_KEY: gr_config_to_mapping(gr)}, message


def test_ranking_scheduler_rejects_explicit_policy(incompatible_ranking_policy):
    config = _config()
    config.additional_config, message = incompatible_ranking_policy
    with pytest.raises(ValueError, match=message):
        scheduler.select_gr_scheduler(config)
    assert config.scheduler_config.scheduler_cls is AsyncScheduler


@pytest.mark.parametrize("requested", [True, False], ids=["requested", "resolved"])
def test_create_engine_config_rejects_ranking_policy(
    incompatible_ranking_policy, requested, monkeypatch, platform
):
    additional, message = incompatible_ranking_policy
    args = NS(model="hstu", worker_cls="auto", additional_config=additional)
    create_native = Mock(return_value=_native_config())
    monkeypatch.setattr(arg_utils, "_ranking_model_requested", lambda model: requested)
    monkeypatch.setattr(arg_utils, "origin_create_engine_config", create_native)

    with pytest.raises(ValueError, match=message):
        arg_utils.create_engine_config(args)
    if requested:
        create_native.assert_not_called()
    else:
        create_native.assert_called_once()


def test_ranking_scheduler_rejects_chunked_prefill_before_clearing_beam(beam_defaults):
    config = _config()
    config.scheduler_config.enable_chunked_prefill = True
    config.additional_config = beam_defaults
    with pytest.raises(ValueError, match="enable_chunked_prefill=False"):
        scheduler.select_gr_scheduler(config)
    assert config.scheduler_config.scheduler_cls is AsyncScheduler
    assert config.additional_config is beam_defaults
    assert GRConfig.from_vllm_config(config).beam_max_width is not None


def test_create_engine_config_resolved_ranking_bypasses_beam(beam_defaults, monkeypatch, platform):
    # Only the resolved HF architecture identifies this model as ranking.
    args = NS(model=None, worker_cls="auto", additional_config=beam_defaults)
    config = _native_config()

    def create_native(native_args, usage_context, headless):
        config.additional_config = native_args.additional_config
        return config

    def select(resolved):
        _assert_beam_disabled(resolved)
        scheduler.select_gr_scheduler(resolved)

    worker_decision = Mock()
    monkeypatch.setattr(arg_utils, "origin_create_engine_config", create_native)
    monkeypatch.setattr(arg_utils, "select_gr_scheduler", select)
    monkeypatch.setattr(arg_utils, "_beam_worker_decision_default", worker_decision)

    assert arg_utils.create_engine_config(args) is config
    _assert_ranking_defaults(config)
    platform.configure_ranking_model.assert_called_once_with(config)
    assert config.scheduler_config.scheduler_cls == scheduler.ASYNC_RANKING_SCHEDULER
    worker_decision.assert_not_called()
    platform.check_and_update_gr_config.assert_not_called()


@pytest.mark.parametrize("profile", ["beam-defaults", "attention-only", "beam-and-attention"])
def test_ranking_scheduler_clears_beam_settings(beam_defaults, profile):
    config = _config()
    if profile == "beam-defaults":
        beam_defaults[GR_CONFIG_KEY].pop("attention-config")
    elif profile == "attention-only":
        beam_defaults[GR_CONFIG_KEY] = gr_config_to_mapping(
            GRConfig(attention_backend=GRAttentionBackend.CUSTOM)
        )
    config.additional_config = beam_defaults

    scheduler.select_gr_scheduler(config)

    assert config.scheduler_config.scheduler_cls == scheduler.ASYNC_RANKING_SCHEDULER
    _assert_beam_disabled(config)
    assert "vllm_gr_limits" in beam_defaults


@pytest.fixture
def beam_scheduler(monkeypatch):
    # Selection and the constructor guard do not need Beam sessions or native KV queues.
    name = f"{sched.__name__}.gr_scheduler"
    if name in sys.modules:
        yield sys.modules[name].GRAsyncScheduler
        return
    monkeypatch.setattr(sched, "beam_async_scheduler", Mock(), raising=False)
    monkeypatch.setattr(sched, "gr_scheduler", None, raising=False)
    from vllm_gr.v1.core.sched.gr_scheduler import GRAsyncScheduler

    try:
        yield GRAsyncScheduler
    finally:
        sys.modules.pop(name)


def test_other_model_keeps_beam_defaults_and_scheduler(beam_defaults, beam_scheduler):
    config = _native_config(ranking=False)
    config.additional_config = beam_defaults
    config.scheduler_config.enable_chunked_prefill = False
    gr = GRConfig.from_vllm_config(config)

    scheduler.select_gr_scheduler(config)

    assert (
        config.scheduler_config.scheduler_cls
        == f"{beam_scheduler.__module__}.{beam_scheduler.__name__}"
    )
    assert GRConfig.from_vllm_config(config).beam_max_width == gr.beam_max_width
    assert gr.beam_max_width is not None
    assert "vllm_gr_limits" in config.additional_config


def test_beam_scheduler_refuses_ranking_model(beam_scheduler, beam_defaults):
    config = _config()
    config.additional_config = beam_defaults
    with pytest.raises(ValueError, match="Dense ranking cannot use the GR Beam scheduler"):
        beam_scheduler(vllm_config=config)


@pytest.mark.parametrize(
    ("native", "expected"), [(Scheduler, RankingScheduler), (AsyncScheduler, AsyncRankingScheduler)]
)
def test_select_ranking_scheduler_copies_shared_config(native, expected):
    config = _config(scheduler_cls=native)
    shared = config.scheduler_config

    scheduler.select_gr_scheduler(config)

    assert config.scheduler_config is not shared
    assert shared.scheduler_cls is native
    assert config.scheduler_config.scheduler_cls == f"{expected.__module__}.{expected.__name__}"


@pytest.mark.parametrize("selected", [RankingScheduler, AsyncRankingScheduler])
def test_already_selected_ranking_scheduler_reuses_config(selected):
    config = _config(scheduler_cls=selected)
    path = f"{selected.__module__}.{selected.__name__}"
    original = config.scheduler_config
    original.scheduler_cls = path
    scheduler.select_gr_scheduler(config)
    assert config.scheduler_config is original
    assert original.scheduler_cls == path


def test_ranking_rejects_custom_scheduler():
    class CustomScheduler(Scheduler):
        pass

    config = _config(scheduler_cls=CustomScheduler)
    with pytest.raises(ValueError, match="Dense ranking requires.*Scheduler"):
        scheduler.select_gr_scheduler(config)


def test_other_model_reuses_native_scheduler_config():
    config = _config(ranking=False, scheduler_cls=Scheduler)
    original = config.scheduler_config
    scheduler.select_gr_scheduler(config)
    assert config.scheduler_config is original
    assert original.scheduler_cls is Scheduler
