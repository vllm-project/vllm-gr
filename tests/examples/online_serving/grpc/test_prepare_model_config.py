# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_test


@pytest.mark.l1  # type: ignore[misc]
def test_read_gr_settings_returns_the_mapping_the_server_consumes(tmp_path: Path) -> None:
    """The reload drivers mutate the settings prepare_model writes.

    prepare_model returns the config path, so those drivers must parse it
    before editing. A Path reaching the server's ``{**config, ...}`` fails with
    "object is not a mapping", which is what this guards against.
    """
    from examples.online_serving.grpc.prepare_model import prepare_model, read_gr_settings

    model, config_path = prepare_model(tmp_path, context_length=128)
    assert model.is_dir()
    assert config_path.is_file()

    settings = read_gr_settings(config_path)
    assert isinstance(settings, dict)
    assert settings["candidate_width"] == [4, 4, 4]
    assert settings["constraint_mode"] == "none"

    # The drivers edit the mapping and hand it to server(), which unpacks it.
    settings["constraint_mode"] = "table"
    unwrapped = {**settings, "admin_port": 1234}
    assert unwrapped["constraint_mode"] == "table"
    assert unwrapped["admin_port"] == 1234
    # Editing the mapping must not silently drop the startup keys the server reads.
    assert unwrapped["beam_width"] == [4, 4, 4]
    assert unwrapped["max_decode_steps"] == 3


@pytest.mark.l1  # type: ignore[misc]
def test_prepare_model_returns_a_path_not_a_mapping(tmp_path: Path) -> None:
    """Pin the contract callers depend on: the second value is a file, not a dict."""
    from examples.online_serving.grpc.prepare_model import prepare_model

    _, config_path = prepare_model(tmp_path, context_length=128)
    assert isinstance(config_path, Path)
    assert config_path.name == "gr-config.yaml"
