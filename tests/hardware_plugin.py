# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Optional device selection shared by the root and standalone Ascend suites."""

import os

import pytest

from tests.helpers.hardware import (
    CARD_COUNTS,
    PLATFORMS,
    SKUS,
    DeviceInventory,
    Hardware,
    marker_expression,
    parse_target,
    probe_devices,
    validate_inventory,
)

_DEVICES: pytest.StashKey[dict[str, DeviceInventory]] = pytest.StashKey()


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--test-hardware", type=parse_target, help="host, cuda:<SKU> or npu:<SKU>")
    parser.addoption("--gr-runner-backend", help="Backend selected by run_test_level.sh")


def pytest_configure(config: pytest.Config) -> None:
    registered = {str(line).split(":", 1)[0].strip() for line in config.getini("markers")}
    for models in SKUS.values():
        for model in models:
            if model not in registered:
                config.addinivalue_line("markers", f"{model}: eligible accelerator model")
    for count in CARD_COUNTS:
        if f"cards_{count}" not in registered:
            config.addinivalue_line("markers", f"cards_{count}: minimum visible accelerators")
    config.stash[_DEVICES] = {}
    target = config.getoption("test_hardware")
    if target:
        # One target applies to the whole invocation. Shared fixtures may
        # choose a runtime before the first function-scoped fixture runs.
        if target.backend in PLATFORMS:
            runner = config.getoption("gr_runner_backend")
            if runner is not None and runner != target.backend:
                raise pytest.UsageError(
                    f"Level runner selected {runner} but pytest received "
                    f"--test-hardware={target.backend}:{target.models[0]}. "
                    "Pass the hardware target directly to run_test_level.sh."
                )
            patch = pytest.MonkeyPatch()
            config.add_cleanup(patch.undo)
            patch.setenv("VLLM_GR_TARGET_DEVICE", target.backend)
        selection = marker_expression(target)
        expr = config.option.markexpr
        config.option.markexpr = f"({expr}) and ({selection})" if expr else selection


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    # Directory conftests have supplied their default platforms. Check the
    # declarations before pytest's -m filter can hide an incompatible model.
    for item in items:
        marks = {mark.name for mark in item.iter_markers()}
        for backend, models in SKUS.items():
            platform = PLATFORMS[backend]
            declared = marks.intersection(models)
            if declared and platform not in marks:
                raise pytest.UsageError(f"{item.nodeid}: {min(declared)} requires {platform}")


def pytest_runtest_setup(item: pytest.Item) -> None:
    # Pytest has already evaluated skip/skipif (including the slow-test skip).
    marks = {mark.name for mark in item.iter_markers()}
    target = item.config.getoption("test_hardware")
    counts = [n for n in CARD_COUNTS if f"cards_{n}" in marks]
    models = {sku for skus in SKUS.values() for sku in skus if sku in marks}
    if not (target or models or counts):
        return
    backends = [backend for backend, mark in PLATFORMS.items() if mark in marks]
    if len(counts) > 1 or ((models or counts) and not backends):
        raise pytest.UsageError(f"{item.nodeid}: invalid hardware markers")
    if not backends:
        return
    # A multi-platform case must check the devices it will actually use.
    # Counting another backend's cards could admit an undersized runner.
    if len(backends) == 1:
        backend = backends[0]
    else:
        backend = target.backend if target else os.environ.get("VLLM_GR_TARGET_DEVICE")
        if backend not in backends:
            raise pytest.UsageError(
                f"{item.nodeid}: select a backend with --test-hardware or "
                "VLLM_GR_TARGET_DEVICE, or use separate platform parameters"
            )
    allowed = tuple(sku for sku in SKUS[backend] if sku in models)
    if models and not allowed:
        pytest.skip(f"No eligible model on the selected {backend} backend")
    devices = item.config.stash[_DEVICES]
    try:
        if backend not in devices:
            devices[backend] = probe_devices(backend)
        inventory = devices[backend]
        validate_inventory(target or Hardware(backend, allowed), inventory)
    except (ImportError, RuntimeError, ValueError, AssertionError, AttributeError, OSError) as exc:
        if not target:
            pytest.skip(f"Hardware unavailable: {exc}")
        message = f"Hardware preflight failed: {exc}"
        if hasattr(item.config, "workerinput"):
            # Let xdist finish reporting the item before it stops scheduling work.
            item.session.shouldfail = message
            pytest.fail(message, pytrace=False)
        pytest.exit(message, returncode=pytest.ExitCode.USAGE_ERROR)
    required = counts[0] if counts else 1
    if len(inventory.names) < required:
        pytest.skip(
            f"Hardware unavailable: requires {required} {backend} cards, "
            f"{len(inventory.names)} visible"
        )
