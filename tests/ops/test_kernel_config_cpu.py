# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Tuned kernel config lookup: file naming, nearest batch, fallback and validation."""

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from vllm_gr.ops.tuning import (
    TUNED_CONFIG_DIR_ENV,
    TunableKernel,
    config_filename,
    get_kernel_config,
    load_kernel_configs,
)
from vllm_gr.ops.tuning.kernel_config import KernelConfig, Shape, _clear_cache

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

DEVICE = "Test_GPU"
SHAPE = {"N": 64, "dtype": "fp32"}


def _default(shape: Shape) -> dict[str, int]:
    return {"BLOCK": int(shape["N"]), "num_warps": 4}


def _validate(config: KernelConfig, shape: Shape) -> None:
    if config["BLOCK"] < int(shape["N"]):
        raise ValueError("BLOCK must cover N")


def _kernel(table_dir: Path) -> TunableKernel:
    return TunableKernel(
        name="toy",
        spec_version=1,
        params=("BLOCK", "num_warps"),
        default=_default,
        validate=_validate,
        table_dir=table_dir,
    )


def _write(root: Path, data: Any) -> None:
    path = root / "toy" / config_filename(SHAPE, DEVICE)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")


def _table(**entries: dict[str, Any]) -> dict[str, Any]:
    return {"spec_version": 1, "triton_version": "x", "timing": "eager", **entries}


@pytest.fixture(autouse=True)  # type: ignore[misc]
def _fresh_cache(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv(TUNED_CONFIG_DIR_ENV, raising=False)
    _clear_cache()
    yield
    _clear_cache()


def test_filename_lists_shape_then_device() -> None:
    assert (
        config_filename({"W": 128, "K": 64, "S": 128, "dtype": "fp32"}, "NVIDIA_H100_NVL")
        == "W=128,K=64,S=128,dtype=fp32,device_name=NVIDIA_H100_NVL.json"
    )


def test_missing_table_uses_default(tmp_path: Path) -> None:
    kernel = _kernel(tmp_path)
    assert load_kernel_configs(kernel, DEVICE, **SHAPE) == {}
    assert get_kernel_config(kernel, DEVICE, 4, **SHAPE) == {"BLOCK": 64, "num_warps": 4}


@pytest.mark.parametrize(  # type: ignore[misc]
    ("kernel_batch", "block"), [(1, 64), (2, 64), (3, 128), (4, 128), (6, 128), (7, 256), (48, 256)]
)
def test_uses_nearest_kernel_batch_and_smaller_on_tie(
    tmp_path: Path, kernel_batch: int, block: int
) -> None:
    _write(
        tmp_path,
        _table(
            **{
                "1": {"BLOCK": 64, "num_warps": 2},
                "4": {"BLOCK": 128, "num_warps": 4},
                "8": {"BLOCK": 256, "num_warps": 8},
            }
        ),
    )
    assert get_kernel_config(_kernel(tmp_path), DEVICE, kernel_batch, **SHAPE)["BLOCK"] == block


def test_environment_directory_takes_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builtin, override = tmp_path / "builtin", tmp_path / "override"
    _write(builtin, _table(**{"1": {"BLOCK": 64, "num_warps": 2}}))
    _write(override, _table(**{"1": {"BLOCK": 512, "num_warps": 16}}))
    monkeypatch.setenv(TUNED_CONFIG_DIR_ENV, str(override))
    assert get_kernel_config(_kernel(builtin), DEVICE, 1, **SHAPE)["BLOCK"] == 512


@pytest.mark.parametrize("with_builtin", [True, False])  # type: ignore[misc]
def test_inaccessible_environment_directory_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_builtin: bool
) -> None:
    builtin, override = tmp_path / "builtin", tmp_path / "override"
    if with_builtin:
        _write(builtin, _table(**{"1": {"BLOCK": 128, "num_warps": 2}}))
    monkeypatch.setenv(TUNED_CONFIG_DIR_ENV, str(override))
    is_file = Path.is_file

    def denied(path: Path) -> bool:
        if path.is_relative_to(override):
            raise PermissionError(13, "Permission denied", str(path))
        return is_file(path)

    monkeypatch.setattr(Path, "is_file", denied)
    expected = 128 if with_builtin else 64
    assert get_kernel_config(_kernel(builtin), DEVICE, 1, **SHAPE)["BLOCK"] == expected


def test_other_device_or_shape_does_not_match(tmp_path: Path) -> None:
    _write(tmp_path, _table(**{"1": {"BLOCK": 512, "num_warps": 2}}))
    kernel = _kernel(tmp_path)
    assert get_kernel_config(kernel, "Other_GPU", 1, **SHAPE)["BLOCK"] == 64
    assert get_kernel_config(kernel, DEVICE, 1, N=32, dtype="fp32")["BLOCK"] == 32


@pytest.mark.parametrize(  # type: ignore[misc]
    "data",
    [
        "{not json",
        [],
        {"spec_version": 2, "1": {"BLOCK": 512, "num_warps": 2}},
        _table(),
        _table(**{"0": {"BLOCK": 512, "num_warps": 2}}),
        _table(**{"1": {"BLOCK": 512}}),
        _table(**{"1": {"BLOCK": 512, "num_warps": 2, "extra": 1}}),
        _table(**{"1": {"BLOCK": 512, "num_warps": True}}),
        _table(**{"1": {"BLOCK": 512.0, "num_warps": 2}}),
        _table(**{"1": {"BLOCK": 512, "num_warps": 2}, "2": {"BLOCK": 32, "num_warps": 2}}),
        # Ambiguous versions and batch keys: the result must not depend on key order.
        {"spec_version": True, "1": {"BLOCK": 512, "num_warps": 2}},
        {"spec_version": 1.0, "1": {"BLOCK": 512, "num_warps": 2}},
        _table(**{"1": {"BLOCK": 512, "num_warps": 2}, "01": {"BLOCK": 128, "num_warps": 2}}),
        '{"spec_version": 1, "1": {"BLOCK": 512, "num_warps": 2}, '
        '"1": {"BLOCK": 128, "num_warps": 2}}',
    ],
)
def test_invalid_table_falls_back_to_default(tmp_path: Path, data: Any) -> None:
    _write(tmp_path, data)
    kernel = _kernel(tmp_path)
    assert load_kernel_configs(kernel, DEVICE, **SHAPE) == {}
    assert get_kernel_config(kernel, DEVICE, 1, **SHAPE) == {"BLOCK": 64, "num_warps": 4}


def test_returned_configs_are_read_only(tmp_path: Path) -> None:
    _write(tmp_path, _table(**{"1": {"BLOCK": 128, "num_warps": 2}}))
    kernel = _kernel(tmp_path)
    for config in (
        get_kernel_config(kernel, DEVICE, 1, **SHAPE),
        get_kernel_config(_kernel(tmp_path / "empty"), DEVICE, 1, **SHAPE),
    ):
        with pytest.raises(TypeError):
            config["BLOCK"] = 1  # type: ignore[index]


def test_environment_directory_passes_strict_vllm_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # vLLM rejects unregistered VLLM_* names under --fail-on-environ-validation.
    from vllm.platforms.interface import Platform

    for name in [name for name in os.environ if name.startswith("VLLM_")]:
        monkeypatch.delenv(name)
    builtin, override = tmp_path / "builtin", tmp_path / "override"
    _write(builtin, _table(**{"1": {"BLOCK": 64, "num_warps": 2}}))
    _write(override, _table(**{"1": {"BLOCK": 512, "num_warps": 16}}))
    monkeypatch.setenv(TUNED_CONFIG_DIR_ENV, str(override))
    Platform.validate_environ(hard_fail=True)
    assert get_kernel_config(_kernel(builtin), DEVICE, 1, **SHAPE)["BLOCK"] == 512
