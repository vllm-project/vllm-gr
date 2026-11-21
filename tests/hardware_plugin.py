# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Optional device selection shared by the root and standalone Ascend suites."""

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
        selection = marker_expression(target)
        expr = config.option.markexpr
        config.option.markexpr = f"({expr}) and ({selection})" if expr else selection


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
    devices = item.config.stash[_DEVICES]
    failures = []
    for backend in backends:
        if target and backend != target.backend:
            continue
        allowed = tuple(sku for sku in SKUS[backend] if sku in models)
        if models and not allowed:
            continue
        try:
            if backend not in devices:
                devices[backend] = probe_devices(backend)
            inventory = devices[backend]
            validate_inventory(target or Hardware(backend, allowed), inventory)
        except (
            ImportError,
            RuntimeError,
            ValueError,
            AssertionError,
            AttributeError,
            OSError,
        ) as exc:
            if target:
                message = f"Hardware preflight failed: {exc}"
                if hasattr(item.config, "workerinput"):
                    # xdist must finish reporting the current item before the
                    # controller stops scheduling work. pytest.exit interrupts it.
                    item.session.shouldfail = message
                    pytest.fail(message, pytrace=False)
                pytest.exit(message, returncode=pytest.ExitCode.USAGE_ERROR)
            failures.append(str(exc))
            continue
        required = counts[0] if counts else 1
        if len(inventory.names) >= required:
            return
        failures.append(f"requires {required} {backend} cards, {len(inventory.names)} visible")
    if not failures:
        raise pytest.UsageError(f"{item.nodeid}: accelerator model requires its platform marker")
    pytest.skip("Hardware unavailable: " + "; ".join(failures))
