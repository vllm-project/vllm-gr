# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Beam Top-K tuner: search space, reference order and table format."""

import json
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from benchmarks.kernels import tune_beam_topk as tuner
from vllm_gr.ops.cuda import beam_selection as bs
from vllm_gr.ops.tuning import (
    TUNED_CONFIG_DIR_ENV,
    config_filename,
    load_kernel_configs,
)
from vllm_gr.ops.tuning.kernel_config import _clear_cache

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.fixture(autouse=True)  # type: ignore[misc]
def _fresh_cache(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv(TUNED_CONFIG_DIR_ENV, raising=False)
    _clear_cache()
    yield
    _clear_cache()


@pytest.mark.parametrize(
    "shape", [(8, 8, 8), (32, 32, 32), (256, 64, 256), (512, 512, 512), (1, 128, 256)]
)  # type: ignore[misc]
def test_search_space_is_valid_distinct_and_starts_with_default(
    shape: tuple[int, int, int],
) -> None:
    space = tuner.search_space(*shape, max_block=4096)
    assert space[0] == tuner.default_config(*shape)
    launches = [tuner._launch(config, *shape) for config in space]
    assert len(set(launches)) == len(space)
    for config in space:
        bs.BEAM_TOPK.validate(asdict(config), tuner._shape(*shape))


def test_single_list_with_fewer_candidates_than_winners_sweeps_local_warps() -> None:
    # 1x128x256: one list padded to 256 lanes; only its warp count can vary.
    space = tuner.search_space(1, 128, 256, max_block=4096)
    assert {config.LOCAL_TILE_SIZE for config in space} == {256}
    assert sorted(config.local_num_warps for config in space) == sorted(tuner.WARPS)


@pytest.mark.parametrize(  # type: ignore[misc]
    ("rounds", "accepted"),
    [
        # A clock change mid-run: pooled medians are 100 vs 96, but four of five rounds tie.
        ([(100, 100), (100, 100), (100, 96), (96, 96), (96, 96)], False),
        ([(100, 95), (96, 92), (100, 96), (98, 94), (97, 93)], True),
        ([(100, 98), (100, 98), (100, 98)], False),
    ],
)
def test_confirmation_uses_the_median_per_round_ratio(
    rounds: list[tuple[float, float]], accepted: bool
) -> None:
    assert tuner.confirms_speedup(rounds, margin=0.03) is accepted


def test_interpreter_runs_never_use_the_gpu_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tuner, "_INTERPRETED", True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert tuner.target_device() == (torch.device("cpu"), tuner.INTERPRETER_DEVICE_NAME)


def test_tuned_tables_load_through_the_runtime_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w, k, s = 64, 64, 64
    space = tuner.search_space(w, k, s, max_block=4096)
    table = {"spec_version": bs.BEAM_TOPK.spec_version, "timing": "eager"}
    table |= {str(batch): asdict(config) for batch, config in enumerate(space, start=1)}
    path = tmp_path / "beam_topk" / config_filename(tuner._shape(w, k, s), "Test_GPU")
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(table), encoding="utf-8")
    monkeypatch.setenv(TUNED_CONFIG_DIR_ENV, str(tmp_path))
    loaded = load_kernel_configs(bs.BEAM_TOPK, "Test_GPU", **tuner._shape(w, k, s))
    assert [dict(loaded[batch]) for batch in sorted(loaded)] == [asdict(c) for c in space]


def test_reference_orders_by_score_then_index_and_reports_masked_lanes() -> None:
    cumulative = torch.tensor([[0.0], [-1.0]])
    logprobs = torch.tensor([[-1.0, float("nan"), -0.0], [0.0, -2.0, float("-inf")]])
    mask = torch.tensor([[True, True, True], [True, True, False]])
    scores, indices = tuner.torch_reference((cumulative, logprobs, mask), 1, 2, 3, 6)
    # -0.0 ranks as 0.0; ties keep the lower flat index; NaN and masked lanes sort last.
    assert indices.tolist() == [[2, 0, 3, 4, 1, -1]]
    assert scores[0, :4].tolist() == [0.0, -1.0, -1.0, -3.0]


def test_reference_pads_a_selection_wider_than_the_candidates() -> None:
    # Step-0 bootstrap: W=1 parent with K=4 candidates selects S=8 slots.
    cumulative = torch.zeros((1, 1))
    logprobs = torch.tensor([[-1.0, -0.5, -2.0, -0.25]])
    mask = torch.ones((1, 4), dtype=torch.bool)
    scores, indices = tuner.torch_reference((cumulative, logprobs, mask), 1, 1, 4, 8)
    assert scores.shape == indices.shape == (1, 8)
    assert indices.tolist() == [[3, 1, 0, 2, -1, -1, -1, -1]]
    assert scores.tolist() == [[-0.25, -0.5, -1.0, -2.0] + [float("-inf")] * 4]


@pytest.mark.parametrize(  # type: ignore[misc]
    ("text", "expected"), [("64x32", [(64, 32, 64)]), ("8x4x2,16x16", [(8, 4, 2), (16, 16, 16)])]
)
def test_parse_shapes(text: str, expected: list[tuple[int, int, int]]) -> None:
    assert tuner.parse_shapes(text) == expected
