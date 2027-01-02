# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Every shipped Beam Top-K table entry returns the default winners on this GPU.

Tables apply only to the device they were tuned on, so each one is copied under
the current device name into an isolated table root to check its configs on
whatever GPU runs the test.
"""

import dataclasses
import json
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

from vllm_gr.ops.cuda import beam_selection as bs
from vllm_gr.ops.cuda.kernel_tuning import (
    TUNED_CONFIG_DIR,
    cuda_device_name,
    tuned_configs_enabled,
)
from vllm_gr.ops.tuning import TUNED_CONFIG_DIR_ENV, config_filename
from vllm_gr.ops.tuning.kernel_config import _clear_cache

pytestmark = [
    pytest.mark.gpu_test,
    pytest.mark.l2,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
    # ROCm also reports CUDA, but the runtime keeps the defaults there.
    pytest.mark.skipif(
        not tuned_configs_enabled(torch.device("cuda")),
        reason="tuned tables are not applied on this device",
    ),
]

TABLES = sorted((TUNED_CONFIG_DIR / bs.BEAM_TOPK.name).glob("*.json"))


@pytest.fixture(autouse=True)  # type: ignore[misc]
def _fresh_cache(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv(TUNED_CONFIG_DIR_ENV, raising=False)
    _clear_cache()
    yield
    _clear_cache()


@pytest.mark.parametrize("path", TABLES, ids=lambda path: path.name.split(",dtype")[0])  # type: ignore[misc]
def test_shipped_table_is_bit_exact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: Path
) -> None:
    fields = dict(item.split("=", 1) for item in path.stem.split(","))
    widths = (int(fields["W"]), int(fields["K"]), int(fields["S"]))
    beam_width, candidate_width, selection_width = widths
    table = json.loads(path.read_text(encoding="utf-8"))
    batches = sorted(int(key) for key in table if key.isdigit())
    device = torch.device("cuda")
    generator = torch.Generator().manual_seed(1304)
    rows = max(batches) * beam_width
    cumulative = torch.randn((rows,), generator=generator).to(device)
    logprobs = torch.randn((rows, candidate_width), generator=generator).to(device)
    logprobs = (logprobs * 16).round() / 16  # exact ties exercise the index tie-break
    valid = (torch.rand((rows, candidate_width), generator=generator) > 0.1).to(device)

    def select(batch: int) -> tuple[torch.Tensor, torch.Tensor]:
        scratch = bs.allocate_beam_selection_scratch(batch, *widths, device)
        scores, flat, _ = bs._hierarchical_topk_out(
            cumulative[: batch * beam_width],
            logprobs[: batch * beam_width],
            valid[: batch * beam_width],
            batch,
            *widths,
            scratch,
            mask_invalid_indices=True,
        )
        return scores[:, :selection_width].clone(), flat[:, :selection_width].clone()

    # An empty table root yields the defaults, even on the device the table is for.
    monkeypatch.setattr(bs, "BEAM_TOPK", dataclasses.replace(bs.BEAM_TOPK, table_dir=tmp_path))
    want = {batch: select(batch) for batch in batches}
    shape = {"W": beam_width, "K": candidate_width, "S": selection_width, "dtype": "fp32"}
    copy = tmp_path / bs.BEAM_TOPK.name / config_filename(shape, cuda_device_name(device))
    copy.parent.mkdir(parents=True)
    copy.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    _clear_cache()
    for batch in batches:
        config = bs._beam_topk_config(device, batch, *widths)
        assert dict(config) == table[str(batch)]
        got_scores, got_flat = select(batch)
        assert torch.equal(got_flat, want[batch][1]), f"kernel batch {batch}: indices"
        assert torch.equal(got_scores, want[batch][0]), f"kernel batch {batch}: scores"
