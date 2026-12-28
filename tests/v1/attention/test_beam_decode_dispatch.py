# mypy: disable-error-code="no-untyped-def,no-untyped-call"
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
from dataclasses import FrozenInstanceError, replace
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from vllm_gr.v1.attention.backends.beam_prefix_policy import (
    PrefixCalibration,
    PrefixPlan,
    PrefixShape,
    remember_calibration,
)
from vllm_gr.v1.attention.backends.cuda.beam_decode_dispatch import (
    FUSED_CONFIG,
    BeamDecodeConfig,
    BeamDecodePlan,
    BeamDecodeStrictError,
    resolve_beam_decode_plan,
    resolve_fused_plan,
)

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]

_SHAPE = PrefixShape(2, 128, 128, 16, 8, 128, "torch.bfloat16", 16)
_SMALL = BeamDecodeConfig(16, 128, 4, 2)
_SHORT = BeamDecodeConfig(16, 64, 4, 1)
_WIDE = BeamDecodeConfig(32, 128, 8, 2)
_HOPPER = BeamDecodeConfig(64, 128, 4, 2, fa_version=3)


def _resolve(shape=_SHAPE, *, capability=(8, 0), version=2, suffix=2, sms=108, lengths=None):
    return resolve_fused_plan(
        shape,
        prefix_lengths=[shape.length] * shape.batch if lengths is None else lengths,
        suffix_length=suffix,
        fa_version=version,
        fingerprint={"capability": capability, "sm_count": sms},
    ).config


def test_sm90_fa2_uses_measured_tile_families_without_sm80_short_tile():
    assert _resolve(
        replace(_SHAPE, batch=1, length=128), capability=(9, 0), sms=114
    ) == _SMALL
    assert _resolve(
        replace(_SHAPE, batch=2, length=512), capability=(9, 0), sms=114
    ) == _SMALL
    assert _resolve(
        replace(_SHAPE, batch=4, length=1024), capability=(9, 0), sms=114
    ) == FUSED_CONFIG
    assert _resolve(
        replace(_SHAPE, batch=1, length=128, dtype="torch.float16"),
        capability=(9, 0),
        sms=114,
    ) == FUSED_CONFIG
    assert _resolve(
        replace(_SHAPE, batch=1, length=128), capability=(9, 0), suffix=1, sms=114
    ) == FUSED_CONFIG
    assert _resolve(
        replace(_SHAPE, batch=2, length=128),
        capability=(9, 0),
        lengths=[128, 64],
        sms=114,
    ) == FUSED_CONFIG
    assert _resolve(
        replace(_SHAPE, batch=2, length=128), capability=(9, 0), lengths=[], sms=114
    ) == FUSED_CONFIG


@pytest.mark.parametrize(
    "changes,expected",
    [
        ({"batch": 1, "length": 16}, _SMALL),
        ({"batch": 1, "length": 256}, _SMALL),
        ({}, _SHORT),
        ({"batch": 1, "width": 256}, _SHORT),
        ({"batch": 4}, _WIDE),
        ({"batch": 2, "width": 256}, _WIDE),
        ({"batch": 3}, _SHORT),
        ({"width": 64}, _SMALL),
        ({"heads": 32, "kv_heads": 16}, _WIDE),
        ({"heads": 32}, _WIDE),
        ({"batch": 1, "length": 15}, FUSED_CONFIG),
        ({"batch": 1, "length": 257}, FUSED_CONFIG),
        ({"length": 129}, FUSED_CONFIG),
        ({"length": 0}, FUSED_CONFIG),
        ({"heads": 8}, FUSED_CONFIG),
        ({"heads": 24}, FUSED_CONFIG),
        ({"dim": 64}, FUSED_CONFIG),
        ({"dtype": "torch.float16"}, FUSED_CONFIG),
    ],
)
def test_sm80_launch_for_uniform_prefixes(changes, expected):
    assert _resolve(replace(_SHAPE, **changes)) == expected


@pytest.mark.parametrize(
    "sms,expected",
    [(0, FUSED_CONFIG), (129, _SMALL), (128, _SHORT), (65, _SHORT), (64, _WIDE)],
)
def test_sm80_grid_thresholds_include_partial_query_tiles(sms, expected):
    # 113 beams * 2 heads require eight 32-row tiles per KV head and request.
    shape = replace(_SHAPE, width=113)
    assert FUSED_CONFIG.query_tiles(shape.width, 2) == 8
    assert _resolve(shape, sms=sms) == expected


@pytest.mark.parametrize(
    "options,expected",
    [
        ({"suffix": 1}, FUSED_CONFIG),
        ({"suffix": 3}, FUSED_CONFIG),
        ({"lengths": []}, FUSED_CONFIG),  # Generic capture has no stable host lengths.
        ({"lengths": [128, 64]}, FUSED_CONFIG),
        ({"lengths": [128]}, FUSED_CONFIG),
        ({"capability": (9, 0)}, _SMALL),
        ({"capability": (12, 0)}, FUSED_CONFIG),
    ],
)
def test_general_fa2_tile(options, expected):
    assert _resolve(**options) == expected


@pytest.mark.parametrize(
    "capability,version,expected",
    [
        ((8, 0), 2, _SHORT),
        ((8, 0), 3, None),
        ((9, 0), 2, _SMALL),
        ((9, 0), 3, _HOPPER),
        ((9, 0), 4, None),
        ((12, 0), 3, None),
        ((8, 9), 2, None),
        ((7, 0), 2, None),
        ((), 2, None),
    ],
)
def test_resolved_flash_attention_version(capability, version, expected):
    assert _resolve(capability=capability, version=version) == expected


@pytest.mark.parametrize(
    "changes",
    [{"dtype": "torch.float16"}, {"dim": 64}, {"heads": 8}, {"block_size": 32}],
)
def test_hopper_unsupported_fa3_geometry_keeps_native_fallback(changes):
    assert _resolve(replace(_SHAPE, **changes), capability=(9, 0), version=3) is None


@pytest.mark.parametrize("lengths", [[], [63, 129]])
def test_hopper_fa3_page64_dispatch(lengths):
    shape = replace(_SHAPE, block_size=64)
    assert _resolve(shape, capability=(9, 0), version=3, lengths=lengths) == _HOPPER


def test_graph_keys_track_specializations_and_ignore_dynamic_prefix_lengths():
    configs = [_resolve(sms=sms) for sms in (0, 129, 128, 64)]
    hopper = _resolve(capability=(9, 0), version=3, lengths=[])
    assert hopper == _HOPPER
    assert _resolve(capability=(9, 0), version=3, lengths=[1, 128]) == hopper
    assert len({config.graph_key for config in [*configs, hopper]}) == 5


def _plan(shape=_SHAPE, **overrides):
    options = dict(
        prefix_lengths=[shape.length] * shape.batch,
        suffix_length=2,
        max_model_len=16384,
        block_table_columns=1024,
        fa_version=2,
        fingerprint={"capability": [8, 0], "sm_count": 108},
        supported_versions=(2, 3),
    )
    return resolve_beam_decode_plan(shape, **(options | overrides))


def test_sm80_graph_counts_only_long_prefix_ctas():
    # Each request needs eight query tiles per KV head, including a partial tile.
    shape = replace(_SHAPE, width=113, length=257)
    device = {"capability": [8, 0], "sm_count": 127}
    plan = _plan(shape, enable_fused=True, fingerprint=device)
    assert plan.kind == "fused" and plan.for_graph(strict=True) is plan
    assert plan.for_graph() == BeamDecodePlan()
    for lengths in ([256, 257], [257], []):
        mixed = _plan(shape, enable_fused=True, prefix_lengths=lengths)
        assert mixed.for_graph() is mixed
    for changes in ({"width": 64}, {"length": 256}, {"batch": 1}):
        assert _plan(replace(shape, **changes), enable_fused=True).for_graph().kind == "fused"
    for capability, sms in (([8, 0], 128), ([8, 0], 0), ([9, 0], 108)):
        device = {"capability": capability, "sm_count": sms}
        assert _plan(shape, enable_fused=True, fingerprint=device).for_graph().kind == "fused"

    startup = _plan(replace(shape, length=1), enable_fused=True)
    assert startup.for_graph() is startup
    assert startup.for_graph(startup=True) == BeamDecodePlan()
    assert startup.for_graph(startup=True, strict=True) is startup


def test_sm90_graph_keeps_fused_when_native_is_unprofitable():
    shape = replace(_SHAPE, batch=4, length=513)
    device = {"capability": [9, 0], "sm_count": 114}
    plan = _plan(
        shape,
        enable_fused=True,
        fa_version=3,
        fingerprint=device,
        supported_versions=(2, 3),
    )
    assert plan.kind == "fused" and plan.config == _HOPPER
    assert plan.native_graph is None
    assert plan.for_graph() is plan
    assert plan.for_graph(strict=True) is plan

    # Startup and live replay both keep the measured fused route.
    short = _plan(
        replace(shape, length=512),
        enable_fused=True,
        fa_version=3,
        fingerprint=device,
        supported_versions=(2, 3),
    )
    assert short.kind == "fused" and short.native_graph is None
    assert short.for_graph() is short
    assert short.for_graph(startup=True) is short
    assert short.for_graph(startup=True, strict=True) is short


def test_sm90_fa2_graph_keeps_fused_for_long_prefix():
    device = {"capability": [9, 0], "sm_count": 114}
    for length in (512, 513, 2048):
        plan = _plan(
            replace(_SHAPE, batch=4, length=length),
            enable_fused=True,
            fa_version=2,
            fingerprint=device,
            supported_versions=(2, 3),
        )
        assert plan.kind == "fused" and plan.config == FUSED_CONFIG
        assert plan.native_graph is None
        assert plan.for_graph() is plan
        assert plan.for_graph(startup=True, strict=True) is plan


def test_calibrated_fa2_has_priority_only_when_the_split_is_usable():
    fingerprint = {"capability": [8, 0], "sm_count": 92}
    geometry = {"heads": 16, "kv_heads": 8, "dim": 128, "dtype": "torch.bfloat16", "block_size": 16}
    shape = PrefixShape(batch=1, width=32, length=10239, **geometry)
    calibrations: dict[tuple[str, str], PrefixCalibration] = {}
    remember_calibration(
        calibrations, fingerprint, geometry, PrefixCalibration(31.6, 9.3e-5, 6.8e-3, 4.0)
    )
    settings = dict(
        fingerprint=fingerprint,
        prefix_policy="auto",
        prefix_calibrations=calibrations,
        enable_fused=True,
    )
    plan = _plan(shape, **settings)
    assert plan.kind == "segmented" and plan.prefix == PrefixPlan(2, 1, 5)
    assert plan.config is None and plan.prefix_length_bucket == 10240
    with pytest.raises(BeamDecodeStrictError, match="beam_decode_strict.*segmented.*prefix_policy"):
        plan.require_fused(2)
    assert plan.graph_variant == (10240, 2, 1, 5)
    assert replace(plan, prefix=PrefixPlan(2, 1, 4)).graph_variant != plan.graph_variant
    assert plan.as_native() == BeamDecodePlan()
    with pytest.raises(FrozenInstanceError):
        plan.reason = "mutated"
    with pytest.raises(ValueError):
        replace(plan, config=FUSED_CONFIG)

    # A bucket may need more columns than the current live prefix. Reject
    # that split before capture, and do not pass its bucket to the fused path.
    shorter = replace(shape, length=9900)
    fused = _plan(shorter, block_table_columns=620, **settings)
    assert fused.kind == "fused" and fused.prefix_length_bucket == 0
    assert fused.shape == shorter
    assert _plan(shape, **(settings | {"prefix_calibrations": {}})).kind == "fused"
    assert _plan(shape, **(settings | {"prefix_policy": "off"})).kind == "fused"
    assert _plan(replace(shape, width=1024), **settings).kind == "fused"
    assert _plan(shape, **(settings | {"enable_fused": False})).kind == "segmented"


@pytest.mark.parametrize(
    "options,reason",
    [
        ({}, None),
        ({"enable_fused": True, "fa_version": None}, "fa_unavailable"),
        ({"enable_fused": True, "fa_version": 3}, "unsupported_fa_version"),
        (
            {"enable_fused": True, "fingerprint": {"capability": [8, 9], "sm_count": 92}},
            "unsupported_device",
        ),
    ],
)
def test_native_plan_keeps_rejection_out_of_graph_identity(options, reason):
    plan = _plan(**options)
    assert plan.kind == "native" and plan.reason == reason
    assert plan.graph_variant == () and plan.prefix_length_bucket == 0
    with pytest.raises(BeamDecodeStrictError, match=reason or "native"):
        plan.require_fused()


def test_fused_plan_keeps_dynamic_lengths_out_of_graph_identity():
    plan = _plan(enable_fused=True)
    assert plan.kind == "fused" and plan.config == _SHORT
    plan.require_fused(2)
    with pytest.raises(BeamDecodeStrictError, match="fa_version_mismatch.*FA2.*requested FA3"):
        plan.require_fused(3)
    assert plan.graph_variant == (0, *_SHORT.graph_key)
    assert _plan(replace(_SHAPE, length=127), enable_fused=True).graph_variant == plan.graph_variant
    ragged = _plan(prefix_lengths=[127, 128], enable_fused=True)
    assert ragged.config == FUSED_CONFIG and ragged.graph_variant != plan.graph_variant


def _stage_metadata(
    monkeypatch,
    *,
    sms=108,
    version=2,
    page=16,
    enable_fused=True,
    prefix_policy="off",
    strict=False,
):
    import torch

    from vllm_gr.v1.attention.backends import beam_prefix_policy
    from vllm_gr.v1.attention.backends.beam_attn_metadata_layout import (
        build_async_batch_layout,
    )
    from vllm_gr.v1.attention.backends.cuda.metadata import build_async

    monkeypatch.setattr(
        beam_prefix_policy,
        "device_fingerprint",
        lambda device: {"capability": [9 if version == 3 else 8, 0], "sm_count": sms},
    )
    rows = _SHAPE.batch * _SHAPE.width
    keys = torch.empty(1, rows, 8, 3, 128, dtype=torch.bfloat16)
    pool = SimpleNamespace(
        unshared_key=keys,
        unshared_value=torch.empty_like(keys),
        num_kv_heads=8,
        head_dim=128,
        max_decode_steps=3,
    )
    context = SimpleNamespace(
        enable_fused_beam_decode=enable_fused,
        beam_decode_strict=strict,
        enable_short_suffix_attention=True,
        decode_step_buf=torch.ones(1, dtype=torch.int32),
        max_decode_steps=3,
        dtype=torch.bfloat16,
        pools=[pool],
    )
    layout = build_async_batch_layout(
        width=_SHAPE.width,
        prompt_lengths=[128, 128],
        decode_step=1,
        block_ids_by_request=[list(range(8)), list(range(8, 16))],
        max_blocks=8,
    )
    return build_async(
        layout=layout,
        views={key: torch.tensor(vals, dtype=torch.int32) for key, vals in layout.items()},
        session=SimpleNamespace(
            is_active=True, context=context, slot=0, beam_width=rows, pools=[pool]
        ),
        mask=torch.ones(rows, dtype=torch.bool),
        slots=torch.full((rows,), -1),
        block_size=page,
        max_model_len=1024,
        num_heads=_SHAPE.heads,
        num_kv_heads=_SHAPE.kv_heads,
        explicit_fa_version=version,
        prefix_policy=prefix_policy,
    )


@pytest.mark.parametrize("sms,expected", [(108, _SHORT), (64, _WIDE)])
def test_stage_graph_keys_use_the_device_launch(monkeypatch, sms, expected):
    from vllm_gr.v1.worker.cuda.beam_decode_graph import attention_graph_variant

    metadata = _stage_metadata(monkeypatch, sms=sms)
    assert metadata.beam_decode_plan.config == expected
    assert metadata.beam_decode_plan.graph_variant == attention_graph_variant(metadata)
    assert attention_graph_variant(metadata) == (0, *expected.graph_key)


@pytest.fixture
def split_selector(monkeypatch):
    from vllm_gr.v1.attention.backends import beam_prefix_policy

    prefix = Mock(return_value=PrefixPlan(2, 1, 4))
    monkeypatch.setattr(beam_prefix_policy, "available_prefix_versions", lambda device: (2, 3, 4))
    monkeypatch.setattr(beam_prefix_policy, "resolve_prefix_plan", prefix)
    return prefix


@pytest.mark.parametrize("enable_fused", [False, True])
@pytest.mark.parametrize("version", [2, 3])
def test_stage_default_uses_decode_selector_before_segmentation(
    monkeypatch, split_selector, enable_fused, version
):
    from vllm_gr.v1.attention.backends import beam_attn_gpu

    selector = Mock(return_value=version)
    monkeypatch.setattr(beam_attn_gpu, "get_flash_attn_version", selector)
    metadata = _stage_metadata(
        monkeypatch, version=None, enable_fused=enable_fused, prefix_policy="auto"
    )
    selector.assert_called_once_with(head_size=128)
    assert split_selector.call_count == (1 if version == 2 else 0)
    # The fixture models SM80, so the optional FA3 launch is unsupported.
    assert metadata.beam_decode_plan.kind == ("segmented" if version == 2 else "native")


@pytest.mark.parametrize("enabled,reason", [(False, None), (True, "batch_invariant")])
def test_stage_disabled_and_batch_invariant_skip_device_selection(monkeypatch, enabled, reason):
    from vllm import envs

    from vllm_gr.v1.attention.backends import beam_attn_gpu

    selector = Mock(side_effect=AssertionError("unexpected selector call"))
    monkeypatch.setattr(beam_attn_gpu, "get_flash_attn_version", selector)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    metadata = _stage_metadata(
        monkeypatch, version=None, enable_fused=enabled, prefix_policy="auto" if enabled else "off"
    )
    assert metadata.beam_decode_plan == BeamDecodePlan(reason=reason)
    assert metadata.prefix_max_seq_len == 1024


@pytest.mark.parametrize(
    "options,reason",
    [
        ({"enable_fused": False}, "fused_disabled"),
        ({"version": 4}, "unsupported_fa_version"),
        ({"version": 3, "page": 32}, "unsupported_geometry"),
        ({"prefix_policy": "auto"}, "segmented"),
        ({}, "batch_invariant"),
    ],
)
@pytest.mark.usefixtures("split_selector")
def test_strict_stage_rejects_nonfused_plan_before_graph_lookup(monkeypatch, options, reason):
    from vllm import envs

    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", reason == "batch_invariant")
    with pytest.raises(BeamDecodeStrictError, match=f"beam_decode_strict.*{reason}"):
        _stage_metadata(monkeypatch, strict=True, **options)


def _layer_inputs(metadata, case):
    import torch

    class CudaQuery(torch.Tensor):  # type: ignore[misc]
        # Slicing this CPU tensor retains its subclass. No CUDA context is needed.
        @property
        def is_cuda(self) -> bool:
            return True

    dtype = torch.float16 if case == "wrong_dtype" else torch.bfloat16
    q = torch.empty(metadata.num_actual_tokens, _SHAPE.heads, _SHAPE.dim, dtype=dtype)
    page = 32 if case == "unsupported_geometry" else metadata.block_size
    keys = torch.empty(16, page, _SHAPE.kv_heads, _SHAPE.dim, dtype=dtype)
    if case == "fa3_alignment":
        keys = keys.new_empty(keys.numel() + 1)[1:].view_as(keys)
    return q.as_subclass(CudaQuery), keys


def _cascade(metadata, q, keys, version):
    import torch

    from vllm_gr.v1.attention.backends.beam_attn_gpu import cascade_attention

    out, values = torch.empty_like(q), torch.empty_like(keys)
    cascade_attention(out, q, keys, values, metadata, None, _SHAPE.dim**-0.5, 0.0, version)


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize(
    "case,actual,reason",
    [
        ("fused", "fused", None),
        ("native", "native", None),
        ("segmented", "segmented", None),
        ("split_layout", "native", "prefix_layout"),
        ("split_columns", "native", "prefix_layout"),
        ("split_lengths", "native", "prefix_layout"),
        ("split_starts", "native", "prefix_layout"),
        ("fa3_alignment", "native", "fa3_alignment"),
        ("wrong_fa", "native", "fa_version_mismatch"),
        ("wrong_dtype", "native", "dtype_mismatch"),
        ("failed_launch", None, None),
    ],
)
def test_stage_layers_execute_and_report_without_replanning(
    monkeypatch, case, actual, reason, strict
):
    """Exercise dispatch on CPU, replacing only the device operations."""
    import torch

    from vllm_gr.v1.attention.backends import (
        beam_attn_gpu,
        beam_fused_decode,
        beam_prefix_kernels,
        beam_prefix_policy,
        beam_short_suffix,
    )
    from vllm_gr.v1.attention.backends.cuda import beam_decode_dispatch

    split = case == "segmented" or case.startswith("split_")
    version, page = (2, 16) if split else (3, 64)
    metadata = _stage_metadata(monkeypatch, version=version, page=page, strict=strict)
    if split:
        metadata.beam_decode_plan = BeamDecodePlan(shape=_SHAPE, prefix=PrefixPlan(2, 1, 4))
        metadata.prefix_max_seq_len = _SHAPE.length
        # Padded rows are valid. Columns and metadata vectors need unit stride.
        metadata.prefix_block_table = torch.empty(2, 16, dtype=torch.int32)[:, :8]
        if case == "split_layout":
            metadata.prefix_block_table = metadata.prefix_block_table[:, :-1]
        elif case == "split_columns":
            metadata.prefix_block_table = torch.empty(2, 16, dtype=torch.int32)[:, ::2]
        elif case == "split_lengths":
            metadata.prefix_seqlens_kv_device = torch.empty(4, dtype=torch.int32)[::2]
        elif case == "split_starts":
            metadata.prefix_cu_seqlens_q_device = torch.empty(6, dtype=torch.int32)[::2]
    if case == "native":
        metadata.beam_decode_plan = metadata.beam_decode_plan.as_native()
    plan = metadata.beam_decode_plan
    observer = metadata.beam_decode_observer = Mock()
    q, keys = _layer_inputs(metadata, case)
    state = (q, torch.empty(_SHAPE.heads, q.shape[0]))
    launch, suffix = Mock(), Mock()
    segmented, native = Mock(return_value=state), Mock(return_value=state)
    monkeypatch.setattr(beam_fused_decode, "fused_beam_decode_attention_", launch)
    monkeypatch.setattr(beam_prefix_kernels, "segmented_prefix", segmented)
    monkeypatch.setattr(beam_short_suffix, "merge_short_suffix_attention", suffix)
    monkeypatch.setattr(beam_attn_gpu, "clear_empty_prefix_states", lambda state, *_: state)
    monkeypatch.setattr(beam_attn_gpu, "flash_attn_varlen_func", native)
    forbidden = Mock(side_effect=AssertionError("unexpected retuning or tensor scalar read"))
    monkeypatch.setattr(beam_prefix_policy, "resolve_prefix_plan", forbidden)
    monkeypatch.setattr(beam_decode_dispatch, "resolve_fused_plan", forbidden)
    monkeypatch.setattr(torch.Tensor, "item", forbidden)

    run = partial(_cascade, metadata, q, keys, 2 if case == "wrong_fa" else version)
    if case == "failed_launch":
        launch.side_effect = RuntimeError("launch failed")
        with pytest.raises(RuntimeError, match="launch failed"):
            run()
        observer.record.assert_not_called()
        return
    if strict and actual != "fused":
        with pytest.raises(BeamDecodeStrictError, match=reason or actual):
            run()
        for operation in (observer.record, launch, native, segmented, suffix):
            operation.assert_not_called()
        return
    run()
    run()
    assert metadata.beam_decode_plan is plan
    assert observer.record.call_args_list == [call(actual, reason)] * 2
    assert launch.call_count == (2 if actual == "fused" else 0)
    assert segmented.call_count == (2 if actual == "segmented" else 0)
    assert native.call_count == (2 if actual == "native" else 0)
    assert suffix.call_count == (0 if actual == "fused" else 2)
    if actual == "fused":
        assert launch.call_args.kwargs["config"] is plan.config
        assert launch.call_args.kwargs["prefix_lengths"] is metadata.prefix_seqlens_kv_device
    if actual == "segmented":
        assert segmented.call_args.kwargs["segments"] == plan.prefix.segments
    if split:
        # Prefix-only entry points get the same checks, without reporting a
        # complete Decode layer or retrying selection after a rejection.
        beam_attn_gpu.prefix_attention(
            q,
            keys,
            torch.empty_like(keys),
            metadata,
            scale=128**-0.5,
            fa_version=version,
            sliding_window_size=None,
            logits_soft_cap=0.0,
        )
        assert (segmented if actual == "segmented" else native).call_count == 3
        assert observer.record.call_count == 2


@pytest.mark.parametrize(
    "reason",
    [
        None,
        "mixed_batch",
        "missing_beam_rows",
        "fused_disabled",
        "prefix_bucket",
        "fa_version_mismatch",
        "unsupported_fa_version",
        "unsupported_geometry",
        "fa3_alignment",
    ],
)
def test_strict_unplanned_decode_never_falls_through_to_native(monkeypatch, reason):
    import torch

    from vllm_gr.v1.attention.backends import beam_attn_gpu, beam_fused_decode

    metadata = _stage_metadata(monkeypatch, version=3, page=64, strict=True)
    metadata.beam_decode_plan = None
    version = 3
    q, keys = _layer_inputs(metadata, reason)
    if reason == "mixed_batch":
        metadata.std_indices = torch.tensor([0])
    elif reason == "missing_beam_rows":
        metadata.prefix_indices = None
    elif reason == "fused_disabled":
        metadata.beam_session.context.enable_fused_beam_decode = False
    elif reason == "prefix_bucket":
        metadata.prefix_length_bucket = 128
    elif reason == "fa_version_mismatch":
        version = 2
    elif reason == "unsupported_fa_version":
        metadata.explicit_fa_version = version = 4
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    launch = Mock()
    forbidden = Mock(side_effect=AssertionError("strict Decode entered a non-fused path"))
    monkeypatch.setattr(beam_fused_decode, "fused_beam_decode_attention_", launch)
    monkeypatch.setattr(beam_attn_gpu, "flash_attn_varlen_func", forbidden)
    monkeypatch.setattr(beam_attn_gpu, "prefix_attention", forbidden)

    run = partial(_cascade, metadata, q, keys, version)
    if reason is None:
        run()
        assert launch.call_args.kwargs["config"] == _HOPPER
    else:
        with pytest.raises(BeamDecodeStrictError, match=f"beam_decode_strict.*{reason}"):
            run()
        launch.assert_not_called()


def test_strict_context_only_applies_to_beam_decode(monkeypatch):
    import torch

    from vllm_gr.v1.attention.backends import beam_attn_gpu

    metadata = _stage_metadata(monkeypatch, strict=True)
    q = torch.empty(metadata.num_actual_tokens, 16, 128)
    keys = torch.empty(16, 16, 8, 128)
    with pytest.raises(BeamDecodeStrictError, match="prefix_only"):
        beam_attn_gpu.prefix_attention(
            q,
            keys,
            keys,
            metadata,
            scale=1.0,
            fa_version=2,
            sliding_window_size=None,
            logits_soft_cap=0.0,
        )
    metadata.is_beam_decode = False
    metadata.prefix_indices = None
    metadata.std_indices = torch.arange(q.shape[0])
    metadata.num_std_indices = q.shape[0]
    standard = Mock(return_value=q)
    monkeypatch.setattr(beam_attn_gpu, "flash_attn_varlen_func", standard)
    _cascade(metadata, q, keys, 2)
    standard.assert_called_once()
