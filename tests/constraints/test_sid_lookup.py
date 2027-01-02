# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Listed SIDs that the loaded catalog lacks: the lookup and its warning."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vllm_gr.config import ConstraintBackendKind
from vllm_gr.constraints import sid_lookup
from vllm_gr.constraints.sid_lookup import AbsentSidLog
from vllm_gr.v1.worker.cuda.v2 import gpu_model_runner_v2_patch as runner_patch

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

_VOCAB = 6
# Root 0 holds (1,2,0) (1,2,1) (1,4,3) (3,5,1) (3,5,4); root 1 holds (1,2,5).
_PAIR_KEYS = np.array([8, 10, 23, 36 + 8], dtype=np.int64)
_OFFSETS = np.array([0, 2, 3, 5, 6], dtype=np.int32)
_CHILDREN = np.array([0, 1, 3, 1, 4, 5], dtype=np.int32)


def _log() -> AbsentSidLog:
    log = AbsentSidLog.build(_PAIR_KEYS, _OFFSETS, _CHILDREN, vocab_size=_VOCAB, trie_count=2)
    assert log is not None
    return log


def _sids(*rows: tuple[int, int, int]) -> np.ndarray:
    return np.array(rows, dtype=np.int32)


def test_lookup_matches_every_possible_sid_of_each_root() -> None:
    held = [{(1, 2, 0), (1, 2, 1), (1, 4, 3), (3, 5, 1), (3, 5, 4)}, {(1, 2, 5)}]
    every = np.stack(np.meshgrid(*[np.arange(_VOCAB)] * 3, indexing="ij"), -1).reshape(-1, 3)
    for trie_id, sids in enumerate(held):
        absent = _log().absent(every.astype(np.int32), trie_id)
        assert {tuple(row) for row in every[~absent].tolist()} == sids


def test_a_worker_warns_once_a_minute_across_catalog_versions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warning, now = Mock(), [100.0]
    monkeypatch.setattr(sid_lookup.logger, "warning", warning)
    monkeypatch.setattr(sid_lookup.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(AbsentSidLog, "_next_log", 0.0)
    log, reloaded = _log(), _log()
    log.check([(0, _sids((1, 2, 0), (3, 5, 4))), (1, None)])
    warning.assert_not_called()
    log.check([(0, _sids((1, 2, 0), (1, 2, 5))), (1, _sids((1, 2, 0)))])
    warning.assert_called_once()
    message, *args = warning.call_args.args
    assert message % tuple(args) == (
        "excluded_sids: ignored 2 of the 3 SIDs one batch listed, because their catalogs "
        "do not hold them; for example, trie_id=0 does not hold (1, 2, 5)"
    )
    with monkeypatch.context() as muted:
        muted.setattr(AbsentSidLog, "absent", Mock(side_effect=AssertionError("looked up")))
        now[0] += 59.0
        reloaded.check([(0, _sids((0, 0, 0)))])
    warning.assert_called_once()
    now[0] += 1.0
    reloaded.check([(0, _sids((1, 2, 1))), (1, _sids((4, 4, 4)))])
    assert warning.call_args.args[1:] == (1, 2, 1, (4, 4, 4))


def test_a_table_whose_keys_overflow_is_not_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    warning = Mock()
    monkeypatch.setattr(sid_lookup.logger, "warning", warning)
    sizes: dict[str, Any] = {"vocab_size": 2**21, "trie_count": 1}
    assert AbsentSidLog.build(_PAIR_KEYS, _OFFSETS, _CHILDREN, **sizes) is not None
    warning.assert_not_called()
    sizes["trie_count"] = 2
    assert AbsentSidLog.build(_PAIR_KEYS, _OFFSETS, _CHILDREN, **sizes) is None
    warning.assert_called_once()


@pytest.mark.parametrize("supported", [False, True])  # type: ignore[misc]
def test_only_a_server_that_takes_lists_keeps_the_copy(
    monkeypatch: pytest.MonkeyPatch, supported: bool
) -> None:
    monkeypatch.setattr(runner_patch, "configure_vocab_slice", Mock())
    monkeypatch.setattr(
        runner_patch,
        "beam_limits",
        lambda config: SimpleNamespace(supports_sid_exclusions=supported),
    )
    tensors = [torch.from_numpy(array) for array in (_PAIR_KEYS, _OFFSETS, _CHILDREN)]
    backend = SimpleNamespace(
        info=SimpleNamespace(
            backend=ConstraintBackendKind.CUDA,
            table_metadata=SimpleNamespace(vocab_size=_VOCAB, trie_count=2),
        ),
        absent_sids=None,
        warmup_stage_topk=Mock(),
        tables=Mock(return_value=(None, None, None, *tensors)),
    )
    runner = SimpleNamespace(model_config=SimpleNamespace(dtype=torch.float16), vllm_config=None)
    runner_patch._warmup_constraint_backend(runner, backend)
    assert (backend.absent_sids is not None) is supported
    if supported:
        assert backend.absent_sids.absent(_sids((1, 2, 5)), 1).tolist() == [False]
    else:
        backend.tables.assert_not_called()
