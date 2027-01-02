# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Host coverage for MLU Beam startup validation and diagnostics."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, sentinel

import pytest

from tests.helpers.mlu_platform import mlu_gr_platform
from tests.helpers.paths import REPO_ROOT
from vllm_gr.config import (
    GRConfig,
    gr_config_from_mapping,
    gr_config_to_mapping,
    load_gr_config,
)
from vllm_gr.config.parser import read_settings

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


@pytest.fixture  # type: ignore[misc]
def platform_and_scheduler(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Mock]:
    platform = mlu_gr_platform(monkeypatch)
    resolve_scheduler = Mock(return_value=sentinel.gr_scheduler_cls)
    monkeypatch.setattr(platform, "get_gr_scheduler_cls", resolve_scheduler)
    return platform, resolve_scheduler


def _config(width: int = 4, /, **overrides: object) -> SimpleNamespace:
    gr: dict[str, object] = {
        "beam_width": [width] * 3,
        "candidate_width": [width] * 3,
        "max_decode_steps": 3,
        "beam_batch_sizes": [1],
        "worker_decision": True,
        "beam_graph_enabled": False,
        "prefill_graph_enabled": False,
        "head_slice": 0,
        "constraint_mode": "table",
        "constraint_table": {
            "backend": "platform",
            "format": "constraint_table_v1",
            "path": "/models/catalog.safetensors",
            "max_top_k": width,
            "digests": {"artifact": "sha256:" + "a" * 64, "tokenizer": "sha256:" + "b" * 64},
        },
    }
    gr.update(overrides)
    return SimpleNamespace(
        additional_config={"vllm_gr": {"gr": gr, "attention-config": {"backend": "CUSTOM"}}},
        model_config=SimpleNamespace(
            enforce_eager=True,
            dtype="torch.bfloat16",
            max_model_len=256,
            hf_config=SimpleNamespace(model_type="qwen3"),
        ),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=max(8, width),
            get_scheduler_cls=Mock(return_value=sentinel.native_scheduler_cls),
        ),
    )


def test_mlu_child_prepares_native_hooks_before_gr_launch(
    platform_and_scheduler: tuple[Any, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm.v1.engine.core import EngineCoreProc

    from vllm_gr import platforms
    from vllm_gr.platforms.mlu import config_patch
    from vllm_gr.v1.engine import engine_core_patch as entry

    platform, _ = platform_and_scheduler
    config = _config()
    config.parallel_config = SimpleNamespace(data_parallel_size=1)
    ordinary = SimpleNamespace(additional_config={})
    native_entry, vendor_entry = Mock(), Mock()
    vendor_entry.__globals__ = {"__name__": "vllm_mlu.mlu_hijack"}
    events: list[str] = []

    def hijack(module: str) -> None:
        assert module == "vllm_mlu.mlu_hijack"
        if EngineCoreProc.run_engine_core is vendor_entry:
            return  # Already imported in the parent or an earlier initialization.
        assert EngineCoreProc.run_engine_core is native_entry
        events.append("vendor")
        monkeypatch.setattr(EngineCoreProc, "run_engine_core", staticmethod(vendor_entry))

    monkeypatch.setattr(platforms, "get_current_gr_platform", Mock(return_value=platform))
    monkeypatch.setitem(platform.prepare_gr_engine.__globals__, "import_module", hijack)
    monkeypatch.setattr(config_patch, "apply_mlu_config_patch", lambda: events.append("config"))
    launch = Mock(side_effect=lambda *args, **kwargs: events.append("launch"))
    monkeypatch.setattr(entry, "_run_gr_core", launch)
    for order in ("vendor_first", "gr_first", "spawn"):
        events.clear()
        launch.reset_mock()
        vendor_entry.reset_mock()
        monkeypatch.setattr(EngineCoreProc, "run_engine_core", staticmethod(native_entry))
        monkeypatch.setattr(entry.run_engine_core, "_original_run_engine_core", None, raising=False)
        if order == "vendor_first":
            hijack("vllm_mlu.mlu_hijack")
        if order != "spawn":
            entry.patch_engine_core_process_entrypoint()
        entry.run_engine_core(vllm_config=config)
        assert events == ["vendor", "config", "launch"]
        launch.assert_called_once_with(platform, dp_rank=0, local_dp_rank=0, vllm_config=config)
        vendor_entry.assert_not_called()
        entry.run_engine_core(vllm_config=ordinary)
        vendor_entry.assert_called_once_with(dp_rank=0, local_dp_rank=0, vllm_config=ordinary)
        launch.assert_called_once()
        native_entry.assert_not_called()
        if order != "spawn":
            assert EngineCoreProc.run_engine_core is entry.run_engine_core
            assert entry.validate_engine_core_entrypoint_patch() is None


def test_accepts_mlu_beam_profile(platform_and_scheduler: tuple[Any, Mock]) -> None:
    platform, resolve_scheduler = platform_and_scheduler
    config = _config()
    platform.check_and_update_gr_config(config)
    resolve_scheduler.assert_called_once_with(sentinel.native_scheduler_cls)


def test_custom_onerec_installation_example_is_a_valid_startup_profile(
    platform_and_scheduler: tuple[Any, Mock], tmp_path: Path
) -> None:
    platform, resolve_scheduler = platform_and_scheduler
    doc = (REPO_ROOT / "docs/getting_started/installation/mlu.md").read_text()
    profile_section = doc.split("### Custom OneRec table", 1)[1]
    example = profile_section.split("```yaml\n", 1)[1].split("```", 1)[0]
    path = tmp_path / "onerec-mlu.yaml"
    path.write_text(
        example.replace("REPLACE_WITH_ARTIFACT_DIGEST", "a" * 64).replace(
            "REPLACE_WITH_TOKENIZER_DIGEST", "b" * 64
        )
    )
    settings = read_settings(path)
    config = _config()
    config.model_config.enforce_eager = settings["enforce-eager"]
    config.model_config.dtype = "torch." + settings["dtype"]
    config.model_config.max_model_len = settings["max-model-len"]
    load_gr_config(path).write_to_vllm_config(config)

    platform.check_and_update_gr_config(config)
    resolve_scheduler.assert_called_once_with(sentinel.native_scheduler_cls)


def test_mlu_beam_limits_identify_vendor_runner_v2(
    platform_and_scheduler: tuple[Any, Mock],
) -> None:
    platform, _ = platform_and_scheduler
    config = _config()
    config.model_config.get_num_kv_heads = Mock(return_value=2)
    config.model_config.get_head_size = Mock(return_value=128)
    config.parallel_config = sentinel.parallel_config
    config.use_v2_model_runner = False

    limits = platform.get_beam_limits(config)

    assert limits.runner_generation == "v2"
    assert limits.max_decode_rows == 4
    assert (limits.local_kv_heads, limits.head_size) == (2, 128)


def test_rejects_unqualified_scheduler_for_mlu_beam(
    platform_and_scheduler: tuple[Any, Mock],
) -> None:
    platform, resolve_scheduler = platform_and_scheduler
    resolve_scheduler.return_value = None
    config = _config()
    with pytest.raises(ValueError, match="vendor AsyncScheduler"):
        platform.check_and_update_gr_config(config)
    resolve_scheduler.assert_called_once_with(sentinel.native_scheduler_cls)


@pytest.mark.parametrize("in_process", [False, True])  # type: ignore[misc]
def test_frontend_cache_release_requires_in_process_engine(
    platform_and_scheduler: tuple[Any, Mock], in_process: bool
) -> None:
    platform, _ = platform_and_scheduler
    platform.release_frontend_accelerator_memory(in_process=in_process)
    if in_process:
        platform.empty_cache.assert_called_once_with()
    else:
        platform.empty_cache.assert_not_called()


def test_non_beam_keeps_native_validation(platform_and_scheduler: tuple[Any, Mock]) -> None:
    platform, resolve_scheduler = platform_and_scheduler
    config = SimpleNamespace(additional_config={"vllm_gr": {"gr": {"head_slice": "auto"}}})
    platform.check_and_update_gr_config(config)
    resolve_scheduler.assert_not_called()


@pytest.mark.parametrize(  # type: ignore[misc]
    ("name", "actual", "required"),
    [
        ("worker_decision", False, True),
        ("head_slice", "auto", 0),
    ],
)
def test_identifies_single_incompatible_beam_option(
    platform_and_scheduler: tuple[Any, Mock], name: str, actual: object, required: object
) -> None:
    platform, resolve_scheduler = platform_and_scheduler
    expected = f"gr.{name}={actual!r} (requires {required!r})"
    with pytest.raises(ValueError) as error:
        platform.check_and_update_gr_config(_config(**{name: actual}))
    assert expected in str(error.value)
    resolve_scheduler.assert_not_called()


@pytest.mark.parametrize("prefill_graph_enabled", [False, True])  # type: ignore[misc]
def test_accepts_qualified_mlu_graph_profiles(
    platform_and_scheduler: tuple[Any, Mock], prefill_graph_enabled: bool
) -> None:
    platform, resolve_scheduler = platform_and_scheduler
    config = _config(beam_graph_enabled=True, prefill_graph_enabled=prefill_graph_enabled)
    platform.check_and_update_gr_config(config)
    resolve_scheduler.assert_called_once_with(sentinel.native_scheduler_cls)


@pytest.mark.parametrize("width", [4, 32, 128])  # type: ignore[misc]
def test_mlu_graphs_default_off_at_all_supported_widths(
    platform_and_scheduler: tuple[Any, Mock], width: int
) -> None:
    platform, resolve_scheduler = platform_and_scheduler
    config = _config(width)
    raw = config.additional_config["vllm_gr"]
    del raw["gr"]["beam_graph_enabled"], raw["gr"]["prefill_graph_enabled"]
    driver = gr_config_from_mapping(raw)
    startup_snapshot = gr_config_to_mapping(driver)
    resolved = platform.resolve_gr_config(gr_config_from_mapping(startup_snapshot))
    resolved.write_to_vllm_config(config)

    platform.check_and_update_gr_config(config)

    assert resolved.beam_graph_enabled is False
    assert resolved.deployment.prefill_graph_enabled is False
    resolve_scheduler.assert_called_once_with(sentinel.native_scheduler_cls)


@pytest.mark.parametrize("width", [32, 128])  # type: ignore[misc]
def test_explicit_decode_graph_enabled_remains_ineligible_at_wide_width(
    platform_and_scheduler: tuple[Any, Mock], width: int
) -> None:
    platform, resolve_scheduler = platform_and_scheduler
    config = _config(width, beam_graph_enabled=True)
    driver = gr_config_from_mapping(config.additional_config["vllm_gr"])
    platform.resolve_gr_config(driver).write_to_vllm_config(config)
    with pytest.raises(ValueError, match="W=K=4"):
        platform.check_and_update_gr_config(config)
    resolve_scheduler.assert_not_called()


@pytest.mark.parametrize(  # type: ignore[misc]
    ("options", "error"),
    [
        ({"paged_decode": 1}, "paged_decode requires a boolean"),
        ({"incorrect": True}, "Unknown gr.backend_options.mlu settings"),
    ],
)
def test_mlu_rejects_invalid_backend_options(
    platform_and_scheduler: tuple[Any, Mock], options: dict[str, object], error: str
) -> None:
    platform, resolve_scheduler = platform_and_scheduler
    config = load_gr_config(overrides={"backend_options": {"mlu": options}})
    with pytest.raises(ValueError, match=error):
        platform.resolve_gr_config(config)
    resolve_scheduler.assert_not_called()


def test_mlu_decode_graph_explicit_enable_leaves_prefill_default_disabled(
    platform_and_scheduler: tuple[Any, Mock],
) -> None:
    platform, _ = platform_and_scheduler
    requested = GRConfig(beam_graph_enabled=True)
    snapshot = gr_config_to_mapping(requested)
    gr = platform.resolve_gr_config(gr_config_from_mapping(snapshot))
    assert gr.beam_graph_enabled is True
    assert gr.deployment.prefill_graph_enabled is False
    assert platform.resolve_gr_config(gr) is gr


def test_rejects_prefill_graph_without_decode_graph(
    platform_and_scheduler: tuple[Any, Mock],
) -> None:
    platform, resolve_scheduler = platform_and_scheduler
    with pytest.raises(ValueError, match="Prefill graphs require GR Decode graphs"):
        platform.check_and_update_gr_config(_config(prefill_graph_enabled=True))
    resolve_scheduler.assert_not_called()


def test_rejects_graph_profile_beyond_maximum_model_length(
    platform_and_scheduler: tuple[Any, Mock],
) -> None:
    platform, resolve_scheduler = platform_and_scheduler
    config = _config(beam_graph_enabled=True)
    config.model_config.max_model_len = 257
    with pytest.raises(ValueError, match="max-model-len <= 256"):
        platform.check_and_update_gr_config(config)
    resolve_scheduler.assert_not_called()
