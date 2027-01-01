# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Default kernel tests to the GPU tier.

Markers are descriptive, so a CPU runner selects them away with ``-m``
rather than relying on an implicit skip. A test that declares any tier itself
(such as an NPU or MLU suite, or a host reference case) keeps it.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from tests.helpers.cuda_graph_pool import isolate_cuda_graph_pool  # noqa: F401

if TYPE_CHECKING:
    from vllm_gr.entrypoints.gr import GRLLM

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


@pytest.fixture(scope="session")  # type: ignore[misc]
def tiny_beam_engine(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple["GRLLM", Path]]:
    from tests.kernels.test_dynamic_beam_model_gpu import build_tiny_engine

    llm, model_path = build_tiny_engine(tmp_path_factory.mktemp("tiny_beam"))
    with llm:
        yield llm, model_path
