# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Default kernel tests to the GPU tier.

Markers are descriptive, so a CPU runner selects them away with ``-m``
rather than relying on an implicit skip. A test that declares any tier itself
(such as an NPU or MLU suite, or a host reference case) keeps it.
"""

from collections.abc import Callable, Iterator
from contextlib import ExitStack
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from tests.helpers import cuda_graph_pool

if TYPE_CHECKING:
    from vllm_gr.entrypoints.gr import GRLLM

isolate_cuda_graph_pool = cuda_graph_pool.isolate_cuda_graph_pool

# Any declared tier wins, including an explicit cpu_test for host-side cases.
_TIER_MARKERS = ("cpu_test", "gpu_test", "npu_test", "mlu_test")
_DIRECTORY = Path(__file__).resolve().parent


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    # pytest passes every collected item to this hook, not only the ones
    # under this directory, so scope the default explicitly.
    for item in items:
        if not item.path.resolve().is_relative_to(_DIRECTORY):
            continue
        if not any(marker in item.keywords for marker in _TIER_MARKERS):
            item.add_marker(pytest.mark.gpu_test)


_EngineFactory = Callable[[bool], tuple["GRLLM", Path]]


@pytest.fixture(scope="session")  # type: ignore[misc]
def _beam_engines(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_EngineFactory]:
    from tests.helpers.tiny_beam import build_tiny_engine

    with ExitStack() as stack:

        @cache
        def get_engine(dense: bool) -> tuple["GRLLM", Path]:
            engine, path = build_tiny_engine(
                tmp_path_factory.mktemp("dense_beam" if dense else "tiny_beam"),
                capacity=16 if dense else 4,
                dense_catalog=dense,
            )
            stack.enter_context(engine)
            return engine, path

        yield get_engine


@pytest.fixture  # type: ignore[misc]
def tiny_beam_engine(
    _beam_engines: _EngineFactory, isolate_cuda_graph_pool: None
) -> tuple["GRLLM", Path]:
    return _beam_engines(False)


@pytest.fixture  # type: ignore[misc]
def dense_beam_engine(_beam_engines: _EngineFactory, isolate_cuda_graph_pool: None) -> "GRLLM":
    return _beam_engines(True)[0]
