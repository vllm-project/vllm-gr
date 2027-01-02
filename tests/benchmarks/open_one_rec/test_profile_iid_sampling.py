# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from benchmarks.open_one_rec import profile_iid_sampling as bench
from tests.constraints.test_table import make_table

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def test_throughput_pairs_seeds_and_times_whole_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    groups = [[[i]] for i in range(24)]
    engine = Mock()
    engine.sample_sids_batch.return_value = [
        SimpleNamespace(counts={(1, 2, 1): 4}, rows_per_stage=(1, 1, 1))
    ]
    # A window reads start, two timestamps per call, then end. Unequal windows
    # distinguish aggregate throughput from averaging the per-window rates.
    ticks: list[int] = []
    for i, seconds in enumerate([1, 1, 1, 3] * 2):
        ticks.extend(i * 10**10 + n for n in range(25))
        ticks.append(i * 10**10 + seconds * 10**9)
    monkeypatch.setattr(bench, "time", SimpleNamespace(perf_counter_ns=iter(ticks).__next__))
    counters = Mock(side_effect=[(24 * i, 12 * i) for i in range(15)] + [(360, 200)])
    monkeypatch.setattr(bench, "prefix_cache_counters", counters)

    result = bench.throughput(engine, groups, 4, {}, make_table(), 48)
    assert result["users_per_s"] == {"unmerged": 6, "shared": 12}
    assert result["speedup"] == 2
    windows = result["windows"]
    assert [w["shared"] for w in windows] == [False, True, True, False] * 2
    assert [w["verified_cache_hits"] for w in windows] == [12] * 7 + [None]
    for window in windows:
        expected = [1, 1] if window["shared"] else [4, 4]
        assert window["widths_from_bags"] == [expected] * 12
    assert all(c.args[0] == "iid_select_arm" for c in engine.collective_rpc.call_args_list)
    for shared in (False, True):
        work = [item for w in windows if w["shared"] == shared for item in w["work"]]
        assert work == [(i % 24, 10000 + i) for i in range(48)]
    assert [
        (c.args[0][0][0], c.kwargs["seed"]) for c in engine.sample_sids_batch.call_args_list
    ] == [item for w in windows for item in w["work"]]


@pytest.mark.parametrize(  # type: ignore[misc]
    ("sid", "count", "error"),
    [
        ((1, 2, 1), 3, "incomplete"),
        ((1, 3, 1), 4, "invalid catalog prefix"),
        ((1, 2, 4), 4, "invalid catalog leaf"),
    ],
)
def test_throughput_rejects_bad_bags(sid: tuple[int, int, int], count: int, error: str) -> None:
    with pytest.raises(RuntimeError, match=error):
        bench.check_bags([SimpleNamespace(counts={sid: count})], 1, 4, make_table())


def test_throughput_control_only_bypasses_nonterminal_grouping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    from vllm_gr.v1.worker.cuda import gpu_iid_sampling as iid
    from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import GPUBeamStageRunner

    worker = bench.IIDProfileWorker()
    execute = GPUBeamStageRunner.execute
    group = iid._group_draws
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)

    def sample(*args: object) -> list[int]:
        draws = torch.zeros(4, dtype=torch.long)
        return list(iid._group_draws(draws, draws, 1)[2].tolist())

    monkeypatch.setattr(iid.GPUIIDSampling, "sample", sample)
    try:
        worker.iid_select_arm(False)
        for step in range(3):
            counts = iid.GPUIIDSampling.sample(None, None, step, 1.0)
            assert counts == ([4] if step == 2 else [1] * 4)
            assert iid._group_draws is group
        assert GPUBeamStageRunner.execute is execute
        worker.iid_select_arm(True)
        assert iid.GPUIIDSampling.sample is sample
        worker.iid_select_arm(False)
    finally:
        worker.iid_finish()
    assert iid.GPUIIDSampling.sample is sample
