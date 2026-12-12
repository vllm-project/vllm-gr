# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Verify config isolation at the Cambricon parser boundary."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import pytest

from vllm_gr.platforms.mlu.config_patch import apply_mlu_config_patch

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


class TestMLUConfigPatch(TestCase):
    def test_transport_keys_are_excluded_only_from_vendor_parse(self) -> None:
        additional = {"vllm_gr": {"gr": {}}, "vllm_gr_limits": {}, "native_option": False}
        config = SimpleNamespace(additional_config=additional, attention_config=SimpleNamespace())

        class VendorConfig:
            @classmethod
            def from_vllm_config(cls, parsed: SimpleNamespace) -> VendorConfig:
                self.assertIs(config.additional_config, additional)
                self.assertIn("vllm_gr", config.additional_config)
                self.assertIn("vllm_gr_limits", config.additional_config)
                self.assertIsNot(parsed, config)
                self.assertEqual(parsed.additional_config, {"native_option": False})
                parsed.attention_config.vendor_normalized = True
                return cls()

        class VendorSubclass(VendorConfig):
            pass

        vendor = ModuleType("vllm_mlu.mlu_config")
        setattr(vendor, "MluConfig", VendorConfig)
        with patch.dict(sys.modules, {vendor.__name__: vendor}):
            self.assertEqual(apply_mlu_config_patch(), 1)
            self.assertEqual(apply_mlu_config_patch(), 0)
            self.assertIsInstance(VendorSubclass.from_vllm_config(config), VendorSubclass)
            self.assertTrue(config.attention_config.vendor_normalized)
            self.assertIs(config.additional_config, additional)

    def test_native_inputs_and_validation_are_preserved(self) -> None:
        config = SimpleNamespace(additional_config={"native_option": "unsupported"})

        class VendorConfig:
            @classmethod
            def from_vllm_config(cls, parsed: SimpleNamespace) -> VendorConfig:
                self.assertIs(parsed, config)
                raise ValueError("unsupported native option")

        vendor = ModuleType("vllm_mlu.mlu_config")
        setattr(vendor, "MluConfig", VendorConfig)
        with patch.dict(sys.modules, {vendor.__name__: vendor}):
            apply_mlu_config_patch()
            with self.assertRaisesRegex(ValueError, "unsupported native option"):
                VendorConfig.from_vllm_config(config)
