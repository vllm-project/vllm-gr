# mypy: disable-error-code="no-untyped-def,no-untyped-call"
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
from dataclasses import replace

import pytest

from vllm_gr.v1.attention.backends.beam_prefix_policy import PrefixShape
from vllm_gr.v1.attention.backends.cuda.beam_decode_dispatch import (
    FUSED_CONFIG,
    BeamDecodeConfig,
    resolve_fused_config,
)

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]

_SHAPE = PrefixShape(2, 128, 128, 16, 8, 128, "torch.bfloat16", 16)
_SMALL = BeamDecodeConfig(16, 128, 4, 2)
_SHORT = BeamDecodeConfig(16, 64, 4, 1)
_WIDE = BeamDecodeConfig(32, 128, 8, 2)
_HOPPER = BeamDecodeConfig(64, 128, 4, 2, fa_version=3)


def _resolve(shape=_SHAPE, *, capability=(8, 0), version=2, suffix=2, sms=108, lengths=None):
    return resolve_fused_config(
        shape,
        prefix_lengths=[shape.length] * shape.batch if lengths is None else lengths,
        suffix_length=suffix,
        fa_version=version,
        capability=capability,
        sm_count=sms,
    )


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
    "options",
    [
        {"suffix": 1},
        {"suffix": 3},
        {"lengths": []},  # Generic capture has no stable host lengths.
        {"lengths": [128, 64]},
        {"lengths": [128]},
        {"capability": (9, 0)},
        {"capability": (12, 0)},
    ],
)
def test_general_fa2_tile(options):
    assert _resolve(**options) == FUSED_CONFIG


@pytest.mark.parametrize(
    "capability,version,expected",
    [
        ((8, 0), 2, _SHORT),
        ((8, 0), 3, None),
        ((9, 0), 2, FUSED_CONFIG),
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


def test_graph_keys_track_specializations_and_ignore_dynamic_prefix_lengths():
    configs = [_resolve(sms=sms) for sms in (0, 129, 128, 64)]
    hopper = _resolve(capability=(9, 0), version=3, lengths=[])
    assert hopper == _HOPPER
    assert _resolve(capability=(9, 0), version=3, lengths=[1, 128]) == hopper
    assert len({config.graph_key for config in [*configs, hopper]}) == 5


@pytest.mark.parametrize("sms,expected", [(108, _SHORT), (64, _WIDE)])
def test_stage_graph_keys_use_the_device_launch(monkeypatch, sms, expected):
    from types import SimpleNamespace

    import torch

    from vllm_gr.v1.attention.backends import beam_prefix_policy
    from vllm_gr.v1.attention.backends.beam_attn_metadata_layout import build_async_batch_layout
    from vllm_gr.v1.attention.backends.cuda.metadata import build_async
    from vllm_gr.v1.worker.cuda.beam_decode_graph import attention_graph_variant

    monkeypatch.setattr(
        beam_prefix_policy,
        "device_fingerprint",
        lambda device: {"capability": [8, 0], "sm_count": sms},
    )
    rows = _SHAPE.batch * _SHAPE.width
    context = SimpleNamespace(
        enable_fused_beam_decode=True,
        max_decode_steps=3,
        dtype=torch.bfloat16,
        pools=[SimpleNamespace(unshared_key=torch.empty(1, rows, 8, 3, 128))],
    )
    layout = build_async_batch_layout(
        width=_SHAPE.width,
        prompt_lengths=[128, 128],
        decode_step=1,
        block_ids_by_request=[list(range(8)), list(range(8, 16))],
        max_blocks=8,
    )
    metadata = build_async(
        layout=layout,
        views={key: torch.tensor(vals, dtype=torch.int32) for key, vals in layout.items()},
        session=SimpleNamespace(is_active=True, context=context),
        mask=torch.ones(rows, dtype=torch.bool),
        slots=torch.full((rows,), -1),
        block_size=16,
        max_model_len=1024,
        num_heads=_SHAPE.heads,
        num_kv_heads=_SHAPE.kv_heads,
        explicit_fa_version=2,
    )
    assert metadata.beam_decode_config == expected
    assert attention_graph_variant(metadata) == (0, *expected.graph_key)
