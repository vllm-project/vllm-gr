# mypy: disable-error-code="no-untyped-def,no-untyped-call"
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.helpers.gr_config import engine_config, worker_config
from vllm_gr.config import GRConfig
from vllm_gr.config.models import DeploymentOptions
from vllm_gr.v1.attention.backends import beam_prefix_policy as policy
from vllm_gr.v1.attention.backends.cuda.beam_decode_policy import (
    FUSED_CONFIG,
    resolve_beam_decode_plan,
)
from vllm_gr.v1.attention.backends.cuda.beam_decode_profiles import (
    BeamDecodeCalibration,
    load_decode_calibration,
    store_decode_calibration,
)
from vllm_gr.v1.worker.cuda.beam_decode_graph import BeamDecodeGraph


@pytest.mark.parametrize(
    "changes",
    [
        {"fa_version": 1},
        {"num_splits": 3},
        {"fa_version": 2, "num_splits": 4},
        {"segments": 4},
        {"segments": True},
    ],
)
def test_invalid_or_unsupported_plans_rejected(changes):
    with pytest.raises(ValueError):
        policy.PrefixPlan(**({"fa_version": 3} | changes))


def test_length_buckets_cover_live_lengths_and_respect_capacity():
    for length in (0, 1, 16, 1023, 1024, 1025, 10240, 12000):
        bucket = policy.prefix_bucket(length, 16, 12000)
        assert length <= bucket <= 12000
        assert bucket % 16 == 0
    assert policy.prefix_bucket(1024, 16, 12000) != policy.prefix_bucket(1025, 16, 12000)


def test_length_and_attention_variants_do_not_alias_and_new_storage_invalidates_them():
    graph = object.__new__(BeamDecodeGraph)
    graph.wrapper = SimpleNamespace(concrete_cudagraph_entries={})
    graph._registries = {}
    graph._bindings = {}
    graph._startup_signatures = {}
    graph.worker = SimpleNamespace()
    variants = [
        (),
        (1024,),
        (16384,),
        (0, *FUSED_CONFIG.graph_key),
        (0, 16, 64, 4, 1),
    ]
    startup_variant = variants[-1]
    for variant in variants:
        graph.select(1, 128, *variant)
        assert not graph.wrapper.concrete_cudagraph_entries
        graph.wrapper.concrete_cudagraph_entries[graph.descriptor] = SimpleNamespace(
            cudagraph=variant
        )
        graph._bindings[graph.signature] = (None, None, None)
        if variant == startup_variant:
            assert not graph.startup_ready(1, 128)
            graph.mark_startup_ready()
    for variant in reversed(variants):
        graph.select(1, 128, *variant)
        assert graph.startup_ready(1, 128)
        assert graph.wrapper.concrete_cudagraph_entries[graph.descriptor].cudagraph == variant
    graph.select(1, 128, *startup_variant).discard_selected()
    assert not graph.startup_ready(1, 128)
    assert graph.select(1, 128).ready
    graph.discard_geometry(1, 128)
    assert not graph._bindings
    assert all(not entries for entries in graph._registries.values())


@pytest.mark.parametrize("v2", [False, True])
@pytest.mark.parametrize("variant", [(1024,), (0, *FUSED_CONFIG.graph_key)])
def test_fixed_width_runner_captures_and_reuses_attention_variant(monkeypatch, v2, variant):
    from unittest.mock import Mock

    from vllm_gr.v1.worker.cuda.v1.gpu_beam_stage_runner_v1 import CudaStageHooksV1
    from vllm_gr.v1.worker.cuda.v2.gpu_beam_stage_runner_v2 import CudaStageHooksV2

    worker = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        vllm_config=worker_config(
            GRConfig(beam_graph_enabled=True, deployment=DeploymentOptions(beam_batch_sizes=(1,)))
        ),
        model=SimpleNamespace(compute_logits=Mock(return_value="logits")),
    )
    graph = Mock(ready=False)
    graph.capture.side_effect = lambda *args, **kwargs: setattr(graph, "ready", True)
    hooks = (CudaStageHooksV2 if v2 else CudaStageHooksV1)(worker)
    monkeypatch.setattr(hooks, "decode_graph", Mock(return_value=graph))
    owner = SimpleNamespace(
        bindings=(None,),
        inputs=SimpleNamespace(width=128),
        dynamic=None,
        metadata=SimpleNamespace(
            prefix_length_bucket=variant[0],
            beam_decode_config=SimpleNamespace(graph_key=variant[1:]) if not variant[0] else None,
        ),
        # Vocabulary slicing is opt-in; a stage without a request keeps the
        # monolithic LM head.
        _head_slice_request=0,
        _head_buffers=SimpleNamespace(release_full=Mock(), release_slice=Mock()),
        _forward_hidden=Mock(),
        _forward=Mock(),
        _decode_logits=Mock(return_value="logits"),
    )
    assert hooks.decode_logits(owner) == "logits"
    assert hooks.decode_logits(owner) == "logits"
    graph.select.assert_called_with(1, 128, *variant)
    graph.capture.assert_called_once_with(owner._forward_hidden, persistent_install=not v2)
    assert graph.replay.call_count == 2
    owner._forward.assert_not_called()


@pytest.fixture
def decode_calibration():
    return BeamDecodeCalibration(
        fingerprint={
            "name": "calibration fixture",
            "capability": [8, 0],
            "sm_count": 80,
            "torch": "torch-version",
            "cuda": "cuda-version",
            "vllm": "vllm-version",
        },
        fa_version=2,
        geometry=("torch.bfloat16", 16, 8, 128, 16),
        context=(16384, 3, "HND"),
        timings={
            (1, 128, 1): {
                128: (85, 120),
                256: (100, 135),
                512: (148, 80),
            },
            (1, 128, 2): {256: (100, 95)},
            (2, 128, 1): {128: (100, 90)},
            (4, 256, 2): {128: (100, 96)},
            (1, 64, 1): {128: (100, 135), 256: None, 512: (148, 80)},
        },
    )


@pytest.mark.l1
@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "length,expected",
    [
        (127, None),
        (128, None),
        (256, None),
        # Interpolated fused latency meets the speedup threshold between these lengths.
        (352, None),
        (380, FUSED_CONFIG),
        (512, FUSED_CONFIG),
        (513, None),
    ],
)
def test_auto_decode_uses_timing_curves_within_the_measured_interval(
    decode_calibration, length, expected
):
    shape = policy.PrefixShape(1, 128, length, 16, 8, 128, "torch.bfloat16", 16)
    assert (
        resolve_beam_decode_plan(
            shape,
            prefix_lengths=[length],
            suffix_length=1,
            fa_version=2,
            fingerprint=decode_calibration.fingerprint,
            calibration=decode_calibration,
            context=decode_calibration.context,
        )
        == expected
    )


@pytest.mark.l1
@pytest.mark.cpu_test
def test_decode_calibration_cache_checks_identity_and_schema(decode_calibration, tmp_path):
    import json

    profile = decode_calibration
    device, geom = profile.fingerprint, profile.geometry
    store_decode_calibration(profile, cache_dir=tmp_path)

    def load(device=device, version=2, geometry=geom, context=profile.context):
        return load_decode_calibration(
            device, version, geometry, context=context, cache_dir=tmp_path
        )

    loaded = load()
    assert loaded is not None and loaded.timings == profile.timings
    assert load(device=device | {"cuda": "other"}) is None
    assert load(version=3) is None
    assert load(geometry=(*geom[:-1], 32)) is None
    assert load(context=(4096, 3, "HND")) is None
    (path,) = tmp_path.glob("*.json")
    document = json.loads(path.read_text())
    # Version 1 recorded three timings per measurement.
    path.write_text(json.dumps(document | {"schema": 1}))
    assert load() is None
    path.write_text("{")
    assert load() is None


@pytest.mark.l1
@pytest.mark.cpu_test
def test_forced_decode_bypasses_timings_but_keeps_kernel_requirements(decode_calibration):
    measured_device = decode_calibration.fingerprint
    shape = policy.PrefixShape(2, 128, 128, 16, 8, 128, "torch.bfloat16", 16)

    def resolve(shape=shape, **overrides):
        args = dict(
            prefix_lengths=[128, 128],
            suffix_length=1,
            fa_version=2,
            fingerprint=measured_device,
            calibration=decode_calibration,
            context=decode_calibration.context,
        )
        return resolve_beam_decode_plan(shape, **(args | overrides))

    assert resolve() == FUSED_CONFIG
    assert resolve(calibration=None) is None
    assert resolve(context=(16384, 4, "HND")) is None
    # The failed intermediate measurement blocks interpolation on either side.
    for length in (200, 256, 384):
        assert (
            resolve(replace(shape, batch=1, width=64, length=length), prefix_lengths=[length])
            is None
        )
    # Reducing latency from 100 to 96 does not meet the 1.05x speedup threshold.
    assert (
        resolve(replace(shape, batch=4, width=256), prefix_lengths=[128] * 4, suffix_length=2)
        is None
    )
    assert resolve(replace(shape, width=256)) is None
    assert resolve(prefix_lengths=[127, 128]) is None
    assert resolve(suffix_length=3) is None
    assert resolve(replace(shape, dtype="torch.float16")) is None
    assert resolve(replace(shape, kv_heads=4)) is None
    for field, other in (
        ("sm_count", 14),
        ("name", "other device"),
        ("torch", "other"),
        ("cuda", "other"),
        ("vllm", "other"),
    ):
        assert resolve(fingerprint=measured_device | {field: other}) is None

    hopper = {"name": "NVIDIA H800", "capability": [9, 0]}
    assert resolve(fingerprint=hopper, fa_version=3) is None
    # With its own timings, FA3 can keep native for a shape that fuses under FA2.
    hopper_calibration = replace(
        decode_calibration,
        fingerprint=hopper,
        fa_version=3,
        timings={(2, 128, 1): {128: (100, 110)}},
    )
    assert resolve(fingerprint=hopper, fa_version=3, calibration=hopper_calibration) is None
    mode = "force_fused"
    assert resolve(mode=mode, fingerprint=hopper, fa_version=3, calibration=None) == FUSED_CONFIG
    assert resolve(mode=mode, prefix_lengths=[127, 128]) == FUSED_CONFIG
    for invalid_shape in (replace(shape, heads=15), replace(shape, dim=256)):
        with pytest.raises(ValueError, match=mode):
            resolve(invalid_shape, mode=mode)
    with pytest.raises(ValueError, match=mode):
        resolve(mode=mode, fa_version=3)
    with pytest.raises(ValueError, match=mode):
        resolve(mode=mode, fingerprint={"capability": [7, 0]})
    with pytest.raises(ValueError, match="Unknown fused Beam decode mode"):
        resolve(mode="fastest")


def test_metadata_buckets_only_when_a_segmented_plan_is_selected(monkeypatch, decode_calibration):
    import torch

    from vllm_gr.v1.attention.backends.beam_attn_metadata_layout import (
        build_async_batch_layout,
    )
    from vllm_gr.v1.attention.backends.cuda.metadata import build_async

    measured_device = decode_calibration.fingerprint
    monkeypatch.setattr(policy, "available_prefix_versions", lambda device: (2,))
    monkeypatch.setattr(policy, "device_fingerprint", lambda device: measured_device)
    monkeypatch.setattr(policy, "multi_processor_count", lambda device: measured_device["sm_count"])
    context = SimpleNamespace(
        max_decode_steps=3,
        dtype=torch.bfloat16,
        pools=[SimpleNamespace(unshared_key=torch.empty(1, 128, 8, 3, 128))],
        enable_fused_beam_decode=True,
        enable_short_suffix_attention=True,
    )

    def build(length, plan, *, step=0, fa_version=2):
        monkeypatch.setattr(policy, "resolve_prefix_plan", lambda shape, **kwargs: plan)
        layout = build_async_batch_layout(
            width=128,
            prompt_lengths=[length],
            decode_step=step,
            block_ids_by_request=[list(range((length + 15) // 16))],
            max_blocks=1024,
        )
        views = {name: torch.tensor(values, dtype=torch.int32) for name, values in layout.items()}
        return build_async(
            prefix_policy="auto",
            beam_decode_calibration=decode_calibration,
            layout=layout,
            views=views,
            session=SimpleNamespace(is_active=True, context=context),
            mask=torch.ones(128, dtype=torch.bool),
            slots=torch.full((128,), -1),
            block_size=16,
            max_model_len=16384,
            num_heads=16,
            num_kv_heads=8,
            explicit_fa_version=fa_version,
        )

    # Tensor.item is forbidden: all bucket dispatch must use existing host mirrors.
    monkeypatch.setattr(torch.Tensor, "item", lambda *args: pytest.fail("device scalar read"))
    segmented = policy.PrefixPlan(2, 1, 4)
    short = build(1023, segmented)
    assert short.prefix_max_seq_len == short.prefix_length_bucket == 1024
    ladder = build(1025, segmented)
    assert ladder.prefix_length_bucket == 2048
    # No plan -> native single graph at model capacity.
    native = build(1025, None)
    assert native.prefix_length_bucket == 0 and native.prefix_max_seq_len == 16384

    assert build(512, segmented).beam_decode_config is None
    fused = build(512, None)
    assert fused.beam_decode_config == FUSED_CONFIG
    assert fused.beam_decode_fa_version == 2
    assert build(256, None, step=1).beam_decode_config == FUSED_CONFIG
    assert build(512, None, fa_version=3).beam_decode_config is None
    assert build(512, None, fa_version=None).beam_decode_config == FUSED_CONFIG
    with monkeypatch.context() as multi:
        from vllm.v1.attention.backends import fa_utils

        multi.setattr(policy, "available_prefix_versions", lambda device: (2, 3))
        multi.setattr(fa_utils, "get_flash_attn_version", lambda *, head_size: 3)
        implicit = build(512, None, fa_version=None)
        assert implicit.beam_decode_fa_version == 3 and implicit.beam_decode_config is None
    context.enable_fused_beam_decode = False
    assert build(512, None).beam_decode_config is None
    context.enable_fused_beam_decode = True
    context.enable_short_suffix_attention = False
    assert build(512, None).beam_decode_config is None
    context.enable_short_suffix_attention = True
    monkeypatch.setattr(
        policy, "device_fingerprint", lambda device: measured_device | {"cuda": "x"}
    )
    assert build(512, None).beam_decode_config is None

    # A forced comparison must select the requested kernel even when a split
    # or the existing Beam implementation would win in automatic dispatch.
    context.beam_decode_policy = "force_fused"
    forced = build(4096, segmented)
    assert forced.beam_decode_config == FUSED_CONFIG
    assert forced.prefix_length_bucket == 0


def test_bucket_ladder_is_1024_aligned_and_splittable():
    for length, expected in ((1024, 1024), (1025, 2048), (10240, 10240), (10241, 11264)):
        bucket = policy.prefix_bucket(length, 16, 16384)
        assert bucket == expected
        assert bucket % policy._LENGTH_BUCKET_STEP == 0
        # The always-available segment counts (2, 4, 8) divide any bucket.
        for segments in (2, 4, 8):
            assert (bucket // 16) % segments == 0
    # The model bound still wins when it is tighter than the ladder step.
    assert policy.prefix_bucket(12000, 16, 12000) == 12000


def test_segment_search_only_uses_exact_splits():
    calibration = policy.PrefixCalibration(
        u_ns_per_token=31.6, c_comp_us=9.3e-5, c_mem_us=6.8e-3, m_us=4.0
    )
    long = policy.PrefixShape(
        batch=1,
        width=32,
        length=10240,
        heads=16,
        kv_heads=8,
        dim=128,
        dtype="torch.bfloat16",
        block_size=16,
    )
    assert calibration.best(long, 92)[0] == 5
    # 1024 tokens is 64 pages: five segments would not divide it evenly.
    short = policy.PrefixShape(
        batch=1,
        width=32,
        length=1024,
        heads=16,
        kv_heads=8,
        dim=128,
        dtype="torch.bfloat16",
        block_size=16,
    )
    assert calibration.best(short, 92)[0] in (1, 2, 4, 8)


def test_calibration_roundtrip_and_lookup(monkeypatch, tmp_path):
    path = tmp_path / "calib.yaml"
    settings = DeploymentOptions(prefix_calibration_path=str(path))
    fingerprint = {"name": "NVIDIA L20", "capability": [8, 9], "sm_count": 92}
    geometry = {"heads": 16, "kv_heads": 8, "dim": 128, "dtype": "torch.bfloat16", "block_size": 16}
    calibration = policy.PrefixCalibration(
        u_ns_per_token=31.6, c_comp_us=9.3e-5, c_mem_us=6.8e-3, m_us=4.0
    )
    assert policy.load_calibration(fingerprint, geometry, settings=settings) is None
    policy.store_calibration(fingerprint, geometry, calibration, settings=settings)
    text = path.read_text(encoding="utf-8")
    assert "Cost model" in text and "u_ns_per_token" in text
    loaded = policy.load_calibration(fingerprint, geometry, settings=settings)
    assert loaded == calibration
    # A different geometry must not reuse the entry.
    assert policy.load_calibration(fingerprint, geometry | {"dim": 64}, settings=settings) is None


@pytest.mark.parametrize("source", ["persisted", "measured", "disabled", "failed"])
def test_startup_calibration_is_a_fixed_memory_snapshot(monkeypatch, tmp_path, source):
    from dataclasses import replace
    from unittest.mock import Mock

    from vllm_gr.v1.attention.backends import beam_prefix_calibrate as calibrate

    path = tmp_path / "calib.yaml"
    settings = DeploymentOptions(prefix_calibration_path=str(path))
    fingerprint = {"name": "NVIDIA L20", "capability": [8, 9], "sm_count": 92}
    geometry = {"heads": 16, "kv_heads": 8, "dim": 128, "dtype": "torch.bfloat16", "block_size": 16}
    calibration = policy.PrefixCalibration(31.6, 9.3e-5, 6.8e-3, 4.0)
    worker = SimpleNamespace(
        device="cuda:0",
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                num_attention_heads=16, num_key_value_heads=8, hidden_size=2048
            ),
            dtype="torch.bfloat16",
            max_model_len=10240,
        ),
        cache_config=SimpleNamespace(block_size=16),
    )
    worker.vllm_config = engine_config(
        prefix_calibration_path=str(path), prefix_calibration=source != "disabled"
    )
    measure = Mock(return_value=calibration)
    monkeypatch.setattr(calibrate, "device_fingerprint", lambda index: fingerprint)
    monkeypatch.setattr(calibrate, "calibrate_prefix_device", measure)
    if source == "persisted":
        policy.store_calibration(fingerprint, geometry, calibration, settings=settings)
    elif source == "failed":
        measure.side_effect = RuntimeError("calibration unavailable")

    result = calibrate.ensure_prefix_calibration(worker)
    assert result == (None if source in ("disabled", "failed") else calibration)
    assert (
        policy.get_calibration(worker._gr_prefix_calibrations, dict(fingerprint), dict(geometry))
        is result
    )
    if source in ("persisted", "disabled"):
        measure.assert_not_called()
    else:
        measure.assert_called_once()

    # File edits, deletion and path overrides cannot change a running worker.
    path.write_text("entries: [", encoding="utf-8")
    path.unlink()

    def unexpected_io(*args, **kwargs):
        pytest.fail("calibration I/O after startup")

    monkeypatch.setattr(policy, "calibration_path", unexpected_io)
    monkeypatch.setattr(calibrate, "load_calibration", unexpected_io)
    monkeypatch.setattr(calibrate, "calibrate_prefix_device", unexpected_io)
    assert calibrate.ensure_prefix_calibration(worker) is result
    calibrations = worker._gr_prefix_calibrations
    shape = policy.PrefixShape(batch=1, width=32, length=10240, **geometry)
    args = {
        "default_version": 2,
        "policy": "auto",
        "calibrations": calibrations,
        "fingerprint": fingerprint,
        "supported_versions": (2,),
        "sm_count": 92,
        "explicit_version": 2,
    }
    expected = policy.PrefixPlan(2, 1, 5) if result is not None else None
    assert policy.resolve_prefix_plan(shape, **args) == expected
    assert policy.resolve_prefix_plan(shape, **args) == expected
    # Request shapes vary while the same startup coefficients remain installed.
    assert policy.resolve_prefix_plan(replace(shape, length=1024, width=128), **args) is None
    assert policy.resolve_prefix_plan(replace(shape, batch=4, width=256), **args) is None
    assert (
        policy.get_calibration(worker._gr_prefix_calibrations, fingerprint, geometry | {"dim": 64})
        is None
    )
    assert (
        policy.get_calibration(
            worker._gr_prefix_calibrations, fingerprint | {"capability": [9, 0]}, geometry
        )
        is None
    )


def test_explicit_fa_version_is_remembered_and_wins(monkeypatch, tmp_path):
    """Request path has no vLLM config context; the start-up choice must win."""
    settings = DeploymentOptions(prefix_calibration_path=str(tmp_path / "calib.yaml"))
    shape = policy.PrefixShape(
        batch=1,
        width=32,
        length=10240,
        heads=16,
        kv_heads=8,
        dim=128,
        dtype="torch.bfloat16",
        block_size=16,
    )
    fingerprint = {"name": "H20", "capability": [9, 0], "sm_count": 92}
    geometry = {"heads": 16, "kv_heads": 8, "dim": 128, "dtype": "torch.bfloat16", "block_size": 16}
    policy.store_calibration(
        fingerprint,
        geometry,
        policy.PrefixCalibration(u_ns_per_token=31.6, c_comp_us=9.3e-5, c_mem_us=6.8e-3, m_us=4.0),
        settings=settings,
    )
    calibrations: dict[tuple[str, str], policy.PrefixCalibration] = {}
    policy.remember_calibration(
        calibrations,
        fingerprint,
        geometry,
        policy.load_calibration(fingerprint, geometry, settings=settings),
    )
    args = {
        "default_version": 2,
        "policy": "auto",
        "calibrations": calibrations,
        "fingerprint": fingerprint,
        "supported_versions": (2, 3),
        "sm_count": 92,
    }
    for version, expected in [(2, policy.PrefixPlan(2, 1, 5)), (3, None)]:
        host = SimpleNamespace(attention_config=SimpleNamespace(flash_attn_version=version))
        assert (
            policy.resolve_prefix_plan(
                shape, explicit_version=policy.configured_fa_version(host), **args
            )
            == expected
        )


def test_broken_optional_backend_is_treated_as_unavailable(monkeypatch):
    import contextlib
    import sys
    from types import ModuleType

    import torch

    # NPU images ship a vllm without the vllm_flash_attn package, so stub it
    # instead of importing it; the probe only needs is_fa_version_supported.
    def fake_supported(version):
        if version == 4:
            # What a broken CuTe install raises on some SM90 images.
            raise AttributeError("module 'cutlass.cute.core' is missing a required symbol")
        return version in (2, 3)

    package = ModuleType("vllm.vllm_flash_attn")
    flash = ModuleType("vllm.vllm_flash_attn.flash_attn_interface")
    monkeypatch.setattr(flash, "is_fa_version_supported", fake_supported, raising=False)
    monkeypatch.setattr(package, "flash_attn_interface", flash, raising=False)
    monkeypatch.setitem(sys.modules, "vllm.vllm_flash_attn", package)
    monkeypatch.setitem(sys.modules, "vllm.vllm_flash_attn.flash_attn_interface", flash)
    monkeypatch.setattr(torch.accelerator, "device_index", lambda index: contextlib.nullcontext())
    policy.available_prefix_versions.cache_clear()
    try:
        assert policy.available_prefix_versions(0) == (2, 3)
    finally:
        policy.available_prefix_versions.cache_clear()


def test_default_on_needs_a_measured_win_and_never_overrides_fa3(monkeypatch, tmp_path):
    settings = DeploymentOptions(prefix_calibration_path=str(tmp_path / "calib.yaml"))
    shape = policy.PrefixShape(
        batch=1,
        width=32,
        length=10240,
        heads=16,
        kv_heads=8,
        dim=128,
        dtype="torch.bfloat16",
        block_size=16,
    )
    fingerprint = {"name": "NVIDIA L20", "capability": [8, 9], "sm_count": 92}
    geometry = {"heads": 16, "kv_heads": 8, "dim": 128, "dtype": "torch.bfloat16", "block_size": 16}
    calibrations: dict[tuple[str, str], policy.PrefixCalibration] = {}
    args = {
        "default_version": 2,
        "policy": "auto",
        "calibrations": calibrations,
        "fingerprint": fingerprint,
        "supported_versions": (2,),
        "sm_count": 92,
    }
    # No calibration yet -> keep the backend's native path.
    assert policy.resolve_prefix_plan(shape, **args) is None
    policy.store_calibration(
        fingerprint,
        geometry,
        policy.PrefixCalibration(u_ns_per_token=31.6, c_comp_us=9.3e-5, c_mem_us=6.8e-3, m_us=4.0),
        settings=settings,
    )
    policy.remember_calibration(
        calibrations,
        fingerprint,
        geometry,
        policy.load_calibration(fingerprint, geometry, settings=settings),
    )
    # 10240 / B1 / W32 on 92 SMs: five segments, a measured 3.6x on L20.
    assert policy.resolve_prefix_plan(shape, **args) == policy.PrefixPlan(2, 1, 5)
    # FA3/FA4 are never overridden: their own split-K heuristic runs instead.
    assert (
        policy.resolve_prefix_plan(
            shape, **(args | {"default_version": 3, "supported_versions": (2, 3)})
        )
        is None
    )
    # Compute-bound wide beam stays native.
    wide = policy.PrefixShape(
        batch=4,
        width=256,
        length=10240,
        heads=16,
        kv_heads=8,
        dim=128,
        dtype="torch.bfloat16",
        block_size=16,
    )
    assert policy.resolve_prefix_plan(wide, **args) is None
    # Single-request wide beam has a predicted win but no headroom over the
    # compute floor: measured on L20 it actually loses 12%, so it stays native.
    narrow_wide = policy.PrefixShape(
        batch=1,
        width=256,
        length=10240,
        heads=16,
        kv_heads=8,
        dim=128,
        dtype="torch.bfloat16",
        block_size=16,
    )
    assert policy.resolve_prefix_plan(narrow_wide, **args) is None
    # The kill switch always wins.
    args["policy"] = "off"
    assert policy.resolve_prefix_plan(shape, **args) is None


def test_short_prefix_stays_native(monkeypatch, tmp_path):
    """A 1024-token prefix is launch bound, so the relative win is not real.

    Measured on L20 with the calibration below: the model predicts a 1.5x prefix
    win at 1024/B1/W128 and the end-to-end request came out 5% slower.
    """
    settings = DeploymentOptions(prefix_calibration_path=str(tmp_path / "calib.yaml"))
    fingerprint = {"name": "NVIDIA L20", "capability": [8, 9], "sm_count": 92}
    geometry = {"heads": 16, "kv_heads": 8, "dim": 128, "dtype": "torch.bfloat16", "block_size": 16}
    policy.store_calibration(
        fingerprint,
        geometry,
        policy.PrefixCalibration(u_ns_per_token=31.6, c_comp_us=9.3e-5, c_mem_us=6.8e-3, m_us=4.0),
        settings=settings,
    )
    calibrations: dict[tuple[str, str], policy.PrefixCalibration] = {}
    policy.remember_calibration(
        calibrations,
        fingerprint,
        geometry,
        policy.load_calibration(fingerprint, geometry, settings=settings),
    )
    args = {
        "default_version": 2,
        "policy": "auto",
        "calibrations": calibrations,
        "fingerprint": fingerprint,
        "supported_versions": (2,),
        "sm_count": 92,
    }
    short = policy.PrefixShape(
        batch=1,
        width=128,
        length=1024,
        heads=16,
        kv_heads=8,
        dim=128,
        dtype="torch.bfloat16",
        block_size=16,
    )
    assert policy.resolve_prefix_plan(short, **args) is None
    long = policy.PrefixShape(
        batch=1,
        width=128,
        length=10240,
        heads=16,
        kv_heads=8,
        dim=128,
        dtype="torch.bfloat16",
        block_size=16,
    )
    assert policy.resolve_prefix_plan(long, **args) is not None


def _short_prefix_args():
    fingerprint = {"name": "NVIDIA L20", "capability": [8, 9], "sm_count": 92}
    geometry = {"heads": 16, "kv_heads": 8, "dim": 128, "dtype": "torch.bfloat16", "block_size": 16}
    calibrations: dict[tuple[str, str], policy.PrefixCalibration] = {}
    policy.remember_calibration(
        calibrations,
        fingerprint,
        geometry,
        policy.PrefixCalibration(u_ns_per_token=31.6, c_comp_us=9.3e-5, c_mem_us=6.8e-3, m_us=4.0),
    )
    shape = policy.PrefixShape(
        batch=1,
        width=128,
        length=1024,
        heads=16,
        kv_heads=8,
        dim=128,
        dtype="torch.bfloat16",
        block_size=16,
    )
    args = {
        "default_version": 2,
        "policy": "auto",
        "calibrations": calibrations,
        "fingerprint": fingerprint,
        "supported_versions": (2,),
        "sm_count": 92,
    }
    return shape, args


@pytest.mark.l1
def test_min_chain_override_admits_short_prefix():
    shape, args = _short_prefix_args()
    assert policy.resolve_prefix_plan(shape, **args) is None
    plan = policy.resolve_prefix_plan(shape, min_chain_us=8, **args)
    assert plan is not None and plan.fa_version == 2 and plan.segments > 1


@pytest.mark.l1
def test_calibration_from_older_schema_is_remeasured(monkeypatch, tmp_path):
    """Schema-1 coefficients were measured with the serial merge kernel."""
    import yaml

    path = tmp_path / "calib.yaml"
    settings = DeploymentOptions(prefix_calibration_path=str(path))
    fingerprint = {"name": "NVIDIA L20", "capability": [8, 9], "sm_count": 92}
    other = {"name": "NVIDIA H20", "capability": [9, 0], "sm_count": 78}
    geometry = {"heads": 16, "kv_heads": 8, "dim": 128, "dtype": "torch.bfloat16", "block_size": 16}
    calibration = policy.PrefixCalibration(31.6, 9.3e-5, 6.8e-3, 4.0)
    policy.store_calibration(fingerprint, geometry, calibration, settings=settings)
    policy.store_calibration(other, geometry, calibration, settings=settings)
    assert policy.load_calibration(fingerprint, geometry, settings=settings) == calibration
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert data["schema"] == policy.CALIBRATION_SCHEMA
    data["schema"] = 1
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    assert policy.load_calibration(fingerprint, geometry, settings=settings) is None
    # Re-measuring one device must not carry stale entries of other devices forward.
    policy.store_calibration(fingerprint, geometry, calibration, settings=settings)
    assert policy.load_calibration(fingerprint, geometry, settings=settings) == calibration
    assert policy.load_calibration(other, geometry, settings=settings) is None


@pytest.mark.l1
@pytest.mark.parametrize("max_model_len", [1043, 10259, 10240, 20000])
def test_calibration_probe_fits_split_layout(monkeypatch, max_model_len):
    """The split probe's page count must divide by 8 or calibration is skipped.

    Before the fix, max_model_len=10259 probed 641 pages and segmented_prefix
    rejected the 8-way layout (648 pages), so no device ever got a calibration.
    """
    import torch

    from vllm_gr.v1.attention.backends import beam_prefix_calibrate as calibrate

    probes = []

    def make_case(batch, width, length, **_):
        probes.append((batch, width, length))
        return object()

    monkeypatch.setattr(calibrate, "_make_case", make_case)
    monkeypatch.setattr(calibrate, "_measure", lambda case, plan, **_: 0.1)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(multi_processor_count=188),
    )
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda *_: None)
    calibrate.calibrate_prefix_device(
        num_heads=16,
        num_kv_heads=8,
        head_dim=128,
        dtype=torch.bfloat16,
        block_size=16,
        max_model_len=max_model_len,
    )
    chain_length = probes[0][2]
    assert probes[1][2] == chain_length  # the split probe reuses the chain length
    assert chain_length % (16 * 8) == 0
    assert 0 < chain_length <= max_model_len


@pytest.mark.l1
def test_calibration_rejects_model_shorter_than_split_probe(monkeypatch):
    import torch

    from vllm_gr.v1.attention.backends import beam_prefix_calibrate as calibrate

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(multi_processor_count=188),
    )
    # Stub the probes so a regression fails on the missing raise, not on CUDA.
    monkeypatch.setattr(calibrate, "_make_case", lambda *args, **kwargs: object())
    monkeypatch.setattr(calibrate, "_measure", lambda case, plan, **_: 0.1)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda *_: None)
    with pytest.raises(ValueError, match="shorter than one split probe"):
        calibrate.calibrate_prefix_device(
            num_heads=16,
            num_kv_heads=8,
            head_dim=128,
            dtype=torch.bfloat16,
            block_size=16,
            max_model_len=100,
        )


@pytest.mark.l1
def test_segmented_plan_requires_explicit_policy_opt_in():
    shape, args = _short_prefix_args()
    args["min_chain_us"] = 8
    # A measured speedup is insufficient to change the default execution path.
    assert DeploymentOptions().prefix_policy == "off"
    assert (
        policy.resolve_prefix_plan(shape, **{k: v for k, v in args.items() if k != "policy"})
        is None
    )
    assert policy.resolve_prefix_plan(shape, **(args | {"policy": "off"})) is None
    plan = policy.resolve_prefix_plan(shape, **args)
    assert plan is not None and plan.segments > 1


pytestmark = pytest.mark.cpu_test
