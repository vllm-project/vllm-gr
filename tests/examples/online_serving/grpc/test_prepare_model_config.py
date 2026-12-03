# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_test


@pytest.mark.l2  # type: ignore[misc]
def test_trie_reload_prepare_returns_server_settings(tmp_path: Path) -> None:
    pytest.importorskip("grpc", minversion="1.84.0")
    pytest.importorskip("google.protobuf", minversion="7.35.1")
    pytest.importorskip("triton", reason="the constraint package imports Triton")
    from tests.e2e.run_trie_reload import prepare

    model, config, first, second = prepare(tmp_path)

    assert model.is_dir()
    assert isinstance(config, dict)
    assert config["candidate_width"] == [4, 4, 4]
    assert config["beam_width"] == [4, 4, 4]
    assert config["max_decode_steps"] == 3
    assert config["constraint_mode"] == "table"
    assert config["constraint_table"]["max_top_k"] == 4
    assert config["constraint_table"]["path"] == str(first)
    assert first.is_file()
    assert second.is_file()


@pytest.mark.l1  # type: ignore[misc]
def test_prepare_model_returns_a_path_not_a_mapping(tmp_path: Path) -> None:
    """Pin the contract callers depend on: the second value is a file, not a dict."""
    from examples.online_serving.grpc.prepare_model import prepare_model

    _, config_path = prepare_model(tmp_path, context_length=128)
    assert isinstance(config_path, Path)
    assert config_path.name == "gr-config.yaml"
    assert config_path.is_file()
