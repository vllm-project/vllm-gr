# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Session fixtures prepare inputs only for tests that request them."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.helpers.artifacts import ensure_dataset, ensure_model, snapshot_spec
from tests.helpers.datasets import download_datasets
from tests.helpers.onerec_artifacts import ensure_onerec_constraints


def _override(name: str) -> Path | None:
    value = os.environ.get(name, "").strip()
    return Path(value).expanduser() if value else None


@pytest.fixture(scope="session")  # type: ignore[misc]
def onerec_model() -> Path:
    spec = snapshot_spec("onerec1b7")
    local = _override("VLLM_GR_TEST_MODEL")
    if local and local.as_posix() == spec.repo_id and not local.is_dir():
        local = None
    path: Path = ensure_model(spec, local_override=local)
    return path


@pytest.fixture(scope="session")  # type: ignore[misc]
def onerec_dataset() -> Path:
    override = _override("VLLM_GR_TEST_DATASET")
    if override is None and os.environ.get("VLLM_GR_ONEREC_DATASET_DIR"):
        # Existing CI overrides may contain only the selected task's files.
        dataset: Path = download_datasets()
        return dataset
    root: Path = ensure_dataset(snapshot_spec("onerec_benchmark"), local_override=override)
    return root / "benchmark_data"


@pytest.fixture(scope="session")  # type: ignore[misc]
def onerec_pid_constraints(onerec_dataset: Path) -> Path:
    return ensure_onerec_constraints(onerec_dataset, mapping="sid2pid")


@pytest.fixture(scope="session")  # type: ignore[misc]
def onerec_iid_constraints(onerec_dataset: Path) -> Path:
    return ensure_onerec_constraints(onerec_dataset, mapping="sid2iid")
