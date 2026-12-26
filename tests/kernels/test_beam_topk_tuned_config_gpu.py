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
    # Duplicate scores so the flat-index tie-break is exercised across lists.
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
