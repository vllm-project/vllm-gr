# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Beam Top-K tuned config selection with mocked CUDA device metadata.

A tuned entry must never make a launch fail: it is skipped when the scratch
allocated for another shape cannot hold it, when its grid exceeds the CUDA
limit, and on ROCm.
"""

import dataclasses
import json
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

from vllm_gr.ops.cuda import beam_selection as bs
from vllm_gr.ops.tuning import (
    TUNED_CONFIG_DIR_ENV,
    config_filename,
    load_kernel_configs,
)
from vllm_gr.ops.tuning.kernel_config import _clear_cache

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

DEVICE = torch.device("cuda", 0)
DEVICE_NAME = "Test_GPU"


@pytest.fixture(autouse=True)  # type: ignore[misc]
def _mock_device(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    builtin = dataclasses.replace(bs.BEAM_TOPK, table_dir=tmp_path / "builtin")
    monkeypatch.setattr(bs, "BEAM_TOPK", builtin)
    monkeypatch.setattr(bs, "cuda_device_name", lambda device: DEVICE_NAME)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setenv(TUNED_CONFIG_DIR_ENV, str(tmp_path))
    _clear_cache()
    yield
    _clear_cache()


def _shape(widths: tuple[int, int, int]) -> dict[str, int | str]:
    beam_width, candidate_width, selection_width = widths
    return {"W": beam_width, "K": candidate_width, "S": selection_width, "dtype": "fp32"}


def _tune(root: Path, widths: tuple[int, int, int], tile_size: int) -> None:
    path = root / "beam_topk" / config_filename(_shape(widths), DEVICE_NAME)
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {"LOCAL_TILE_SIZE": tile_size, "local_num_warps": 4, "fan_in": 4, "merge_num_warps": 4}
    path.write_text(json.dumps({"spec_version": 1, "1": entry}), encoding="utf-8")


@pytest.mark.parametrize(  # type: ignore[misc]
    ("allocated", "launched", "tile_size"),
    [
        # Prefill selects W=8 winners from one compact parent of K=64.
        ((8, 64, 8), (1, 64, 8), 16),
        # Final ranking of 64 beams after three steps, returning 32 sequences.
        ((1, 8256, 64), (1, 8256, 32), 64),
        # Fixed-column final ranking bounds the pool at W*K.
        ((1, 8256, 64), (1, 4096, 64), 64),
    ],
)
def test_tuned_config_that_overflows_reused_scratch_keeps_default(
    tmp_path: Path,
    allocated: tuple[int, int, int],
    launched: tuple[int, int, int],
    tile_size: int,
) -> None:
    _tune(tmp_path, launched, tile_size)
    slots = bs.beam_selection_scratch_slots(*allocated, DEVICE)
    assert slots == bs.beam_selection_scratch_slots(*allocated)
    assert bs._beam_topk_config(DEVICE, 1, *launched)["LOCAL_TILE_SIZE"] == tile_size
    config = bs._beam_topk_config(DEVICE, 1, *launched, slots)
    assert dict(config) == bs._default_beam_topk_config(_shape(launched))
    list_count, _ = bs._beam_selection_tiling(*launched, config["LOCAL_TILE_SIZE"])
    assert list_count * launched[2] <= slots


def test_scratch_sized_without_a_device_keeps_default(tmp_path: Path) -> None:
    # Callers may size scratch through the three-argument API, which ignores tables.
    widths = (64, 64, 64)
    _tune(tmp_path, widths, 64)
    legacy = bs.beam_selection_scratch_slots(*widths)
    config = bs._beam_topk_config(DEVICE, 1, *widths, legacy)
    assert dict(config) == bs._default_beam_topk_config(_shape(widths))
    tuned_slots = bs.beam_selection_scratch_slots(*widths, DEVICE)
    assert bs._beam_topk_config(DEVICE, 1, *widths, tuned_slots)["LOCAL_TILE_SIZE"] == 64


def test_tuned_config_that_fits_reused_scratch_is_kept(tmp_path: Path) -> None:
    _tune(tmp_path, (1, 64, 8), 64)
    slots = bs.beam_selection_scratch_slots(8, 64, 8, DEVICE)
    assert bs._beam_topk_config(DEVICE, 1, 1, 64, 8, slots)["LOCAL_TILE_SIZE"] == 64


def test_tuned_config_beyond_cuda_grid_limit_is_rejected(tmp_path: Path) -> None:
    entry = {"LOCAL_TILE_SIZE": 32, "local_num_warps": 4, "fan_in": 2, "merge_num_warps": 4}
    # 65,535 lists of 32 is the largest grid; one more candidate needs another list.
    bs._validate_beam_topk_config(entry, _shape((1, 65535 * 32, 32)))
    with pytest.raises(ValueError, match="grid limit"):
        bs._validate_beam_topk_config(entry, _shape((1, 65535 * 32 + 1, 32)))

    widths = (1, 2098176, 32)  # final ranking of W=K=1024 after three steps
    _tune(tmp_path, widths, 32)
    assert load_kernel_configs(bs.BEAM_TOPK, DEVICE_NAME, **_shape(widths)) == {}
    config = bs._beam_topk_config(DEVICE, 1, *widths)
    assert bs._beam_selection_tiling(*widths, config["LOCAL_TILE_SIZE"])[0] == 8196


def test_rocm_keeps_default_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    widths = (64, 64, 64)
    _tune(tmp_path, widths, 64)
    assert bs._beam_topk_config(DEVICE, 1, *widths)["LOCAL_TILE_SIZE"] == 64
    monkeypatch.setattr(torch.version, "hip", "6.4")
    _clear_cache()
    assert dict(bs._beam_topk_config(DEVICE, 1, *widths)) == bs._default_beam_topk_config(
        _shape(widths)
    )
    assert bs.beam_selection_scratch_slots(*widths, DEVICE) == bs.beam_selection_scratch_slots(
        *widths
    )
