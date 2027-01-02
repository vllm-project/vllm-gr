# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Tuned launch configs for the hierarchical Beam Top-K.

The default config must reproduce the untuned launch, and any valid tuned
config must return bit-identical winners from scratch sized for every entry.
"""

import dataclasses
import json
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

from vllm_gr.ops.cuda import beam_selection as bs
from vllm_gr.ops.cuda.kernel_tuning import cuda_device_name
from vllm_gr.ops.tuning import TUNED_CONFIG_DIR_ENV, config_filename
from vllm_gr.ops.tuning.kernel_config import _clear_cache

pytestmark = [
    pytest.mark.gpu_test,
    pytest.mark.l2,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
]


# Tuned tables apply to NVIDIA only; ROCm also reports CUDA but keeps defaults.
requires_tuned_tables = pytest.mark.skipif(
    torch.version.hip is not None, reason="tuned tables are not applied on ROCm"
)


@pytest.fixture(autouse=True)  # type: ignore[misc]
def _fresh_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    # Hide the built-in tables so results do not depend on the test device.
    builtin = dataclasses.replace(bs.BEAM_TOPK, table_dir=tmp_path / "builtin")
    monkeypatch.setattr(bs, "BEAM_TOPK", builtin)
    monkeypatch.delenv(TUNED_CONFIG_DIR_ENV, raising=False)
    _clear_cache()
    yield
    _clear_cache()


def _shape(beam_width: int, candidate_width: int, selection_width: int) -> dict[str, int | str]:
    return {"W": beam_width, "K": candidate_width, "S": selection_width, "dtype": "fp32"}


def _write_table(root: Path, shape: dict[str, int | str], entries: dict[str, object]) -> None:
    path = root / "beam_topk" / config_filename(shape, cuda_device_name(torch.device("cuda")))
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"spec_version": 1, **entries}), encoding="utf-8")


@pytest.mark.parametrize(  # type: ignore[misc]
    ("widths", "expected"),
    [
        ((32, 32, 32), (256, 8, 8, 8)),
        ((128, 128, 128), (256, 8, 8, 16)),
        ((256, 64, 256), (256, 8, 8, 16)),
        ((512, 512, 512), (256, 8, 4, 16)),
        ((1024, 1024, 1024), (256, 16, 2, 16)),
        ((1, 1024, 256), (256, 8, 8, 16)),
    ],
)
def test_default_config_matches_untuned_heuristics(
    widths: tuple[int, int, int], expected: tuple[int, int, int, int]
) -> None:
    config = bs._beam_topk_config(torch.device("cuda"), 1, *widths)
    assert tuple(config[name] for name in bs.BEAM_TOPK.params) == expected


@requires_tuned_tables  # type: ignore[misc]
@pytest.mark.parametrize("batch_size", [1, 3])  # type: ignore[misc]
def test_tuned_config_is_bit_exact_with_scratch_for_every_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, batch_size: int
) -> None:
    beam_width = candidate_width = selection_width = 64
    widths = (beam_width, candidate_width, selection_width)
    device = torch.device("cuda")
    generator = torch.Generator().manual_seed(977)
    rows = batch_size * beam_width
    cumulative = torch.randn((rows,), generator=generator).to(device)
    logprobs = torch.randn((rows, candidate_width), generator=generator).to(device)
    valid = (torch.rand((rows, candidate_width), generator=generator) > 0.1).to(device)
    # Duplicate adjacent scores so the flat-index tie-break is exercised within
    # a list; test_ties_across_lists_break_by_flat_index covers the merge.
    logprobs[:, 1::2] = logprobs[:, ::2]

    def select() -> tuple[torch.Tensor, torch.Tensor]:
        scratch = bs.allocate_beam_selection_scratch(batch_size, *widths, device)
        scores, flat, _ = bs._hierarchical_topk_out(
            cumulative, logprobs, valid, batch_size, *widths, scratch, mask_invalid_indices=True
        )
        return scores[:, :selection_width].clone(), flat[:, :selection_width].clone()

    want_scores, want_flat = select()
    default_slots = bs.beam_selection_scratch_slots(*widths)

    # Batch 1 uses many small lists and a 16-way merge, batch 4 one wide list.
    _write_table(
        tmp_path,
        _shape(*widths),
        {
            "1": {"LOCAL_TILE_SIZE": 64, "local_num_warps": 2, "fan_in": 16, "merge_num_warps": 8},
            "4": {
                "LOCAL_TILE_SIZE": 4096,
                "local_num_warps": 16,
                "fan_in": 2,
                "merge_num_warps": 4,
            },
        },
    )
    monkeypatch.setenv(TUNED_CONFIG_DIR_ENV, str(tmp_path))
    _clear_cache()

    tuned = bs._beam_topk_config(device, batch_size, *widths)
    assert tuned["LOCAL_TILE_SIZE"] == (64 if batch_size == 1 else 4096)
    assert bs.beam_selection_scratch_slots(*widths, device) == 64 * selection_width
    assert bs.beam_selection_scratch_slots(*widths, device) > default_slots
    got_scores, got_flat = select()
    assert torch.equal(got_flat, want_flat)
    assert torch.equal(got_scores, want_scores)


@pytest.mark.parametrize(  # type: ignore[misc]
    "entry",
    [
        None,
        # 64 one-beam lists merged 16-way, then 4-way.
        pytest.param(
            {"LOCAL_TILE_SIZE": 64, "local_num_warps": 2, "fan_in": 16, "merge_num_warps": 8},
            marks=requires_tuned_tables,
        ),
        # 32 two-beam lists merged pairwise over five levels.
        pytest.param(
            {"LOCAL_TILE_SIZE": 128, "local_num_warps": 4, "fan_in": 2, "merge_num_warps": 4},
            marks=requires_tuned_tables,
        ),
    ],
)
def test_ties_across_lists_break_by_flat_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entry: dict[str, int] | None
) -> None:
    widths = (64, 64, 64)
    device = torch.device("cuda")
    if entry is not None:
        _write_table(tmp_path, _shape(*widths), {"1": entry})
        monkeypatch.setenv(TUNED_CONFIG_DIR_ENV, str(tmp_path))
        _clear_cache()
        assert dict(bs._beam_topk_config(device, 1, *widths)) == entry
    # Every candidate scores zero, so every list ties with every other.
    cumulative = torch.zeros((64,), device=device)
    logprobs = torch.zeros((64, 64), device=device)
    valid = torch.ones((64, 64), dtype=torch.bool, device=device)
    scratch = bs.allocate_beam_selection_scratch(1, *widths, device)
    scores, flat, _ = bs._hierarchical_topk_out(
        cumulative, logprobs, valid, 1, *widths, scratch, mask_invalid_indices=True
    )
    assert torch.equal(flat[0, :64].cpu(), torch.arange(64, dtype=torch.int32))
    assert torch.equal(scores[0, :64].cpu(), torch.zeros(64))


def test_out_of_range_tuned_config_is_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    widths = (64, 64, 64)
    default = dict(bs._beam_topk_config(torch.device("cuda"), 1, *widths))
    _write_table(
        tmp_path,
        _shape(*widths),
        {"1": {"LOCAL_TILE_SIZE": 64, "local_num_warps": 4, "fan_in": 128, "merge_num_warps": 8}},
    )
    monkeypatch.setenv(TUNED_CONFIG_DIR_ENV, str(tmp_path))
    _clear_cache()
    assert dict(bs._beam_topk_config(torch.device("cuda"), 1, *widths)) == default


@requires_tuned_tables  # type: ignore[misc]
def test_caller_scratch_sized_without_a_device_survives_a_tuned_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Caller-owned buffers sized through the original three-argument API.
    width, device = 64, torch.device("cuda")
    generator = torch.Generator().manual_seed(1304)
    cumulative = torch.randn((width, 1), generator=generator).to(device)
    tokens = torch.randint(0, 1000, (width, width), generator=generator, dtype=torch.int32)
    tokens = tokens.to(device)
    logprobs = torch.randn((width, width), generator=generator).to(device)
    sequence = torch.zeros((1, width, 4), dtype=torch.int32, device=device)
    slots = bs.beam_selection_scratch_slots(width, width, width)
    inputs = (cumulative, tokens, logprobs, sequence)

    def decode() -> tuple[torch.Tensor, ...]:
        outputs = bs.beam_search_group_cuda(*inputs, current_step=1, top_k=width)
        out = tuple(torch.full_like(value, 7) for value in outputs)
        scratch = [
            torch.empty((1, slots), dtype=dtype, device=device)
            for dtype in (torch.float32, torch.int32, torch.float32, torch.int32)
        ]
        bs.beam_search_group_cuda_out(
            *inputs,
            current_step=1,
            top_k=width,
            out_token_ids=out[0],
            out_parent_indices=out[1],
            out_scores=out[2],
            out_parent_count_prefix=out[3],
            out_sequence=out[4],
            local_scores=scratch[0],
            local_flat_indices=scratch[1],
            merge_scores=scratch[2],
            merge_flat_indices=scratch[3],
        )
        for got, want in zip(out[:4], outputs[:4]):
            assert torch.equal(got, want)
        return out

    untuned = decode()
    _write_table(
        tmp_path,
        _shape(width, width, width),
        {"1": {"LOCAL_TILE_SIZE": 64, "local_num_warps": 2, "fan_in": 16, "merge_num_warps": 8}},
    )
    monkeypatch.setenv(TUNED_CONFIG_DIR_ENV, str(tmp_path))
    _clear_cache()
    assert bs._beam_topk_config(device, 1, width, width, width)["LOCAL_TILE_SIZE"] == 64
    assert bs.beam_selection_scratch_slots(width, width, width, device) > slots
    for got, want in zip(decode(), untuned):
        assert torch.equal(got, want)
