# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Every shipped tuned config table must load; an invalid one would be ignored silently."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from vllm_gr.ops.cuda import beam_selection as bs
from vllm_gr.ops.cuda.kernel_tuning import TUNED_CONFIG_DIR
from vllm_gr.ops.tuning import (
    TUNED_CONFIG_DIR_ENV,
    config_filename,
    load_kernel_configs,
)
from vllm_gr.ops.tuning.kernel_config import _clear_cache

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

KERNELS = {kernel.name: kernel for kernel in (bs.BEAM_TOPK,)}
TABLES = sorted(TUNED_CONFIG_DIR.glob("*/*.json"))


@pytest.fixture(autouse=True)  # type: ignore[misc]
def _fresh_cache(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv(TUNED_CONFIG_DIR_ENV, raising=False)
    _clear_cache()
    yield
    _clear_cache()


def test_tables_are_shipped() -> None:
    assert TABLES


@pytest.mark.parametrize("path", TABLES, ids=lambda path: f"{path.parent.name}/{path.name}")  # type: ignore[misc]
def test_shipped_table_loads(path: Path) -> None:
    kernel = KERNELS[path.parent.name]
    fields = dict(item.split("=", 1) for item in path.stem.split(","))
    device_name = fields.pop("device_name")
    shape: dict[str, int | str] = {
        key: int(value) if value.isdigit() else value for key, value in fields.items()
    }
    assert config_filename(shape, device_name) == path.name
    assert load_kernel_configs(kernel, device_name, **shape)
