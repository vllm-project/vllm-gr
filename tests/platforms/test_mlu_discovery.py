# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Exercise built-in MLU discovery without a vendor runtime or accelerator."""

from __future__ import annotations

import sys
import unittest
from types import ModuleType
from unittest.mock import patch

import pytest

from vllm_gr.platforms import BUILTIN_PROBES

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

_PLATFORM_PATH = "vllm_gr.platforms.mlu.platform.MLUGRPlatform"


class TestMLUDiscovery(unittest.TestCase):
    def test_probe_requires_native_identity_and_mlu_device(self) -> None:
        class MLUPlatform:
            device_type = "mlu"

        MLUPlatform.__module__ = "vllm_mlu.platforms.mlu"
        MLUPlatform.__qualname__ = "MLUPlatform"

        class WorkerPlatform(MLUPlatform):
            pass

        class DifferentDevice(MLUPlatform):
            device_type = "cpu"

        foreign_type = type(
            "MLUPlatform", (), {"__module__": "other_platforms.mlu", "device_type": "mlu"}
        )
        vllm = ModuleType("vllm")
        platforms = ModuleType("vllm.platforms")
        with patch.dict(sys.modules, {"vllm": vllm, "vllm.platforms": platforms}):
            for platform_class, expected in (
                (MLUPlatform, _PLATFORM_PATH),
                (WorkerPlatform, _PLATFORM_PATH),
                (DifferentDevice, None),
                (foreign_type, None),
            ):
                with self.subTest(platform_class=platform_class):
                    setattr(platforms, "current_platform", platform_class())
                    self.assertEqual(BUILTIN_PROBES["mlu"](), expected)


if __name__ == "__main__":
    unittest.main()
