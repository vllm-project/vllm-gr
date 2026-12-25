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
        attention = SimpleNamespace()
        replacement = SimpleNamespace(indexer_kv_dtype="int8")
        config = SimpleNamespace(additional_config=additional, attention_config=attention)

        class VendorConfig:
            @classmethod
            def from_vllm_config(cls, parsed: SimpleNamespace) -> VendorConfig:
                self.assertIs(config.additional_config, additional)
                self.assertIn("vllm_gr", config.additional_config)
                self.assertIn("vllm_gr_limits", config.additional_config)
                self.assertIsNot(parsed, config)
                self.assertEqual(parsed.additional_config, {"native_option": False})
                parsed.attention_config.vendor_normalized = True
                parsed.attention_config = replacement
                parsed.additional_config["vendor_scratch"] = True
                return cls()

        class VendorSubclass(VendorConfig):
            pass

        vendor = ModuleType("vllm_mlu.mlu_config")
        setattr(vendor, "MluConfig", VendorConfig)
        with patch.dict(sys.modules, {vendor.__name__: vendor}):
            self.assertEqual(apply_mlu_config_patch(), 1)
            self.assertEqual(apply_mlu_config_patch(), 0)
            self.assertIsInstance(VendorSubclass.from_vllm_config(config), VendorSubclass)
            self.assertTrue(attention.vendor_normalized)
            self.assertIs(config.attention_config, replacement)
            self.assertIs(config.additional_config, additional)
            self.assertNotIn("vendor_scratch", additional)

    def test_attention_replacement_reaches_live_config_when_vendor_validation_fails(self) -> None:
        additional = {"vllm_gr": {"gr": {}}, "indexer_online_quantization": True}
        config = SimpleNamespace(additional_config=additional, attention_config=object())
        replacement = SimpleNamespace(indexer_kv_dtype="int8")

        class VendorConfig:
            @classmethod
            def from_vllm_config(cls, parsed: SimpleNamespace) -> VendorConfig:
                self.assertIsNot(parsed, config)
                parsed.attention_config = replacement
                raise ValueError("unsupported native option")

        vendor = ModuleType("vllm_mlu.mlu_config")
        setattr(vendor, "MluConfig", VendorConfig)
        with patch.dict(sys.modules, {vendor.__name__: vendor}):
            apply_mlu_config_patch()
            with self.assertRaisesRegex(ValueError, "unsupported native option"):
                VendorConfig.from_vllm_config(config)
        self.assertIs(config.attention_config, replacement)
        self.assertIs(config.additional_config, additional)

    def test_native_inputs_and_validation_are_preserved(self) -> None:
        class NativeOptions:
            def compute_hash(self) -> str:
                return "native-options"

        for additional in ({"native_option": "unsupported"}, NativeOptions()):
            with self.subTest(additional=type(additional).__name__):
                self._check_native_delegation(additional)

    def _check_native_delegation(self, additional: object) -> None:
        config = SimpleNamespace(additional_config=additional)

        class VendorConfig:
            @classmethod
            def from_vllm_config(cls, parsed: SimpleNamespace) -> VendorConfig:
                self.assertIs(parsed, config)
                self.assertIs(parsed.additional_config, additional)
                raise ValueError("unsupported native option")

        vendor = ModuleType("vllm_mlu.mlu_config")
        setattr(vendor, "MluConfig", VendorConfig)
        with patch.dict(sys.modules, {vendor.__name__: vendor}):
            apply_mlu_config_patch()
            with self.assertRaisesRegex(ValueError, "unsupported native option"):
                VendorConfig.from_vllm_config(config)
