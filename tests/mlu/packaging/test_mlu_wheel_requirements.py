# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Enforce the MLU wheel dependency policy without an installed vendor runtime."""

from runpy import run_path

import pytest

from tests.helpers.paths import REPO_ROOT
from tools.packaging.wheel_requirements import (
    check_exact_pins,
    unconditional_specifiers,
)

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def test_mlu_target_declares_only_approved_dependency_pins() -> None:
    load = run_path(str(REPO_ROOT / "setup.py"))["load_requirements"]
    requirements = unconditional_specifiers(load(REPO_ROOT / "requirements/mlu.txt"))
    assert requirements["numpy"] == {"==2.2.6"}
    assert requirements["opencv-python-headless"] == {"==4.14.0.94"}
    assert requirements["pandas"] == {"==2.3.3"}
    assert requirements.keys().isdisjoint(
        {"vllm", "vllm-mlu", "torch", "torch-mlu", "torch-mlu-ops", "triton"}
    )


def test_mlu_wheel_rejects_conflicting_numpy_constraints() -> None:
    target = ["numpy==2.2.6"]
    conflicting = [*target, "NumPy<2"]
    wheel = unconditional_specifiers(conflicting)

    with pytest.raises(ValueError, match="Wrong wheel constraints for numpy"):
        check_exact_pins(target, wheel)
    # Building a wheel from a conflicting source file must not make it pass.
    with pytest.raises(ValueError, match="Conflicting target constraints for numpy"):
        check_exact_pins(conflicting, wheel)


def test_mlu_pin_check_normalizes_names_and_excludes_extra_requirements() -> None:
    target = ["opencv-python-headless==4.14.0.94"]
    wheel = unconditional_specifiers(
        ["OpenCV_Python.Headless==4.14.0.94", 'opencv-python-headless<4; extra == "dev"']
    )
    check_exact_pins(target, wheel)
