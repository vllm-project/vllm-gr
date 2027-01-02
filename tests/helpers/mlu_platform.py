# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Load the GR MLU platform for host tests without a native vendor install."""

import sys
from runpy import run_path
from types import ModuleType
from unittest.mock import Mock

import pytest

from tests.helpers.paths import REPO_ROOT
from vllm_gr.platforms.interface import GRPlatform


def mlu_gr_platform(monkeypatch: pytest.MonkeyPatch) -> GRPlatform:
    class VendorPlatform:
        device_type = "mlu"
        empty_cache = Mock()

    vendor = ModuleType("vllm_mlu.platforms.mlu")
    setattr(vendor, "MLUPlatform", VendorPlatform)
    monkeypatch.setitem(sys.modules, vendor.__name__, vendor)
    module = run_path(
        str(REPO_ROOT / "vllm_gr/platforms/mlu/platform.py"),
        run_name="vllm_gr.platforms.mlu.platform",
    )
    platform: GRPlatform = module["MLUGRPlatform"]()
    return platform
