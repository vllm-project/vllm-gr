# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Exercise static policy without importing the test sources."""

from pathlib import Path
from typing import Any, cast

import pytest

from tools.ci.check_test_markers import check_file

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def source(
    tmp_path: Path,
    text: str,
    name: str = "test_case.py",
    inventory: dict[str, Any] | None = None,
) -> list[str]:
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return cast(list[str], check_file(path, inventory or {}, tmp_path))


def test_missing_level_and_device(tmp_path: Path) -> None:
    assert len(source(tmp_path, "def test_new(): pass")) == 2


def test_inherited_markers_and_class(tmp_path: Path) -> None:
    assert not source(
        tmp_path,
        "pytestmark = pytest.mark.cpu_test\n@pytest.mark.l2\nclass TestX:\n def test_new(self): pass",
    )


def test_directory_default_and_inventory(tmp_path: Path) -> None:
    assert not source(
        tmp_path,
        "def test_new(): pass",
        "tests/kernels/test_case.py",
        {"tests/kernels/test_case.py::test_new": "l2"},
    )


def test_conflicting_inventory(tmp_path: Path) -> None:
    assert source(
        tmp_path,
        "pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]\ndef test_new(): pass",
        inventory={"test_case.py::test_new": "l2"},
    )


def test_parameter_marks_do_not_hide_unmarked_case(tmp_path: Path) -> None:
    text = "pytestmark = pytest.mark.cpu_test\n@pytest.mark.parametrize('x', [pytest.param(1, marks=pytest.mark.l1), 2])\ndef test_new(x): pass"
    assert len(source(tmp_path, text)) == 1


def test_no_import_execution(tmp_path: Path) -> None:
    assert not source(
        tmp_path,
        "raise RuntimeError('never execute')\npytestmark = [pytest.mark.cpu_test, pytest.mark.l1]\ndef test_new(): pass",
    )


@pytest.mark.parametrize("default", [None, "l1"])  # type: ignore[misc]
def test_inventory_rules_defer_case_consistency(tmp_path: Path, default: str | None) -> None:
    policy: dict[str, Any] = {"rules": [{"level": "l1"}, {"level": "l2"}]}
    if default is not None:
        policy["default"] = default
    text = "pytestmark = pytest.mark.cpu_test\n@pytest.mark.parametrize('n', [pytest.param(1, marks=pytest.mark.l1), pytest.param(2, marks=pytest.mark.l2)])\ndef test_new(n): pass"
    assert not source(tmp_path, text, inventory={"test_case.py::test_new": policy})
    policy["rules"] = [{"level": "l9"}]
    assert any(
        "invalid inventory" in e
        for e in source(tmp_path, text, inventory={"test_case.py::test_new": policy})
    )


def test_conditional_module_and_class_marks(tmp_path: Path) -> None:
    text = "try:\n import pytest\nexcept ImportError:\n pass\nelse:\n pytestmark = pytest.mark.npu_test\n@pytest.mark.l2\ndef test_new(): pass"
    assert not source(tmp_path, text)
    assert not source(
        tmp_path,
        "class TestX:\n if flag:\n  pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]\n def test_new(self): pass",
    )
    # A function-local variable cannot mark its enclosing module.
    assert (
        len(source(tmp_path, "def helper():\n pytestmark = pytest.mark.l1\ndef test_new(): pass"))
        == 2
    )


def test_keyword_argvalues_and_parameter_data(tmp_path: Path) -> None:
    prefix = "pytestmark = pytest.mark.cpu_test\n"
    assert not source(
        tmp_path,
        prefix
        + "@pytest.mark.parametrize(argnames='n', argvalues=[pytest.param(1, marks=pytest.mark.l1)])\ndef test_new(n): pass",
    )
    assert source(
        tmp_path,
        prefix
        + "@pytest.mark.parametrize('n', [pytest.param(pytest.mark.l1)])\ndef test_new(n): pass",
    )
    assert source(
        tmp_path, prefix + "@pytest.mark.parametrize('n', [pytest.mark.l1])\ndef test_new(n): pass"
    )
