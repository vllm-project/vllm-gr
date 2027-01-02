# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""End-to-end smoke run of the Beam Top-K tuner on a small shape."""

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

from benchmarks.kernels import tune_beam_topk as tuner
from vllm_gr.ops.cuda import beam_selection as bs
from vllm_gr.ops.cuda.kernel_tuning import cuda_device_name
from vllm_gr.ops.tuning import TUNED_CONFIG_DIR_ENV, load_kernel_configs
from vllm_gr.ops.tuning.kernel_config import _clear_cache

pytestmark = [
    pytest.mark.gpu_test,
    pytest.mark.l2,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
]


@pytest.fixture(autouse=True)  # type: ignore[misc]
def _fresh_cache(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv(TUNED_CONFIG_DIR_ENV, raising=False)
    _clear_cache()
    yield
    _clear_cache()


@pytest.mark.parametrize("timing", ["eager", "graph"])  # type: ignore[misc]
def test_tuner_writes_tables_the_runtime_accepts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, timing: str
) -> None:
    tuner.main(
        [
            "--shapes=16x16",
            "--batches=1,2",
            "--quick",
            f"--timing={timing}",
            "--trials=1",
            "--calls=20",
            "--confirm-rounds=1",
            f"--out={tmp_path}",
        ]
    )
    shape = tuner._shape(16, 16, 16)
    files = list((tmp_path / "tuned_configs" / "beam_topk").glob("*.json"))
    assert [path.name for path in files] == [
        f"W=16,K=16,S=16,dtype=fp32,device_name={cuda_device_name(torch.device('cuda'))}.json"
    ]
    assert json.loads(files[0].read_text(encoding="utf-8"))["timing"] == timing
    monkeypatch.setenv(TUNED_CONFIG_DIR_ENV, str(tmp_path / "tuned_configs"))
    loaded = load_kernel_configs(bs.BEAM_TOPK, cuda_device_name(torch.device("cuda")), **shape)
    assert sorted(loaded) == [1, 2]
    for name in ("summary.md", "candidates.csv", "env.json"):
        assert (tmp_path / name).stat().st_size > 0


def test_tuner_accepts_a_bootstrap_selection_wider_than_the_candidates(tmp_path: Path) -> None:
    # W=1, K=4, S=8: the kernel pads four slots that the reference must match.
    tuner.main(
        [
            "--shapes=1x4x8",
            "--mode=per-request",
            "--quick",
            "--trials=1",
            "--calls=20",
            "--confirm-rounds=1",
            f"--out={tmp_path}",
        ]
    )
    assert list((tmp_path / "tuned_configs" / "beam_topk").glob("W=1,K=4,S=8,*.json"))
