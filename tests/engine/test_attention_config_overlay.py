# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import argparse
import json
from types import SimpleNamespace

import pytest

from vllm_gr.config import parser as config_parser
from vllm_gr.engine import startup

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_attention_config_overlay_preserves_version_and_explicit_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attention-config", type=json.loads)
    monkeypatch.setattr(startup, "_native_parser", lambda: parser)
    defaults = {"attention_config": {"flash_attn_version": 3}}
    monkeypatch.setattr(config_parser, "common_engine_defaults", lambda: defaults)

    # Both official GPU gates supply this Python argument.
    options = {"attention_config": {"backend": "CUSTOM"}}
    assert startup.resolve_native_settings(None, options)["attention_config"] == {
        "backend": "CUSTOM",
        "flash_attn_version": 3,
    }
    # Explicit native CLI JSON values are converted before merging.
    from_cli = {"attention_config": '{"flash_attn_version": 2}'}
    doc = {"attention-config": {"backend": "CUSTOM"}}
    assert startup.resolve_native_settings(doc, from_cli)["attention_config"] == {
        "backend": "CUSTOM",
        "flash_attn_version": 2,
    }
    typed = SimpleNamespace(backend="CUSTOM", flash_attn_version=2)
    assert (
        startup.resolve_native_settings(doc, {"attention_config": typed})["attention_config"]
        is typed
    )
    assert defaults == {"attention_config": {"flash_attn_version": 3}}
