# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""Host policy tests: selection, legacy compatibility, and preflight failures."""

from __future__ import annotations

import os
import shutil
from types import SimpleNamespace

import pytest

from tests.helpers.hardware import (
    SKUS,
    DeviceInventory,
    Hardware,
    model_from_name,
    parse_target,
    probe_devices,
    validate_inventory,
)
from tests.helpers.paths import REPO_ROOT

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]
pytest_plugins = ("pytester",)


@pytest.mark.parametrize(
    "backend,name,expected",
    [
        ("cuda", "NVIDIA L20", "L20"),
        ("cuda", "NVIDIA A100-SXM4-80GB", "A100"),
        ("cuda", "NVIDIA H800 PCIe", "H800"),
        ("cuda", "NVIDIA H100 80GB HBM3", "H100"),
        ("cuda", "NVIDIA L4", "L4"),
        ("cuda", "NVIDIA B200", "B200"),
        ("cuda", "NVIDIA L40S", None),
        ("cuda", "NVIDIA A1000", None),
        ("npu", "Ascend910B2", "A2"),
        ("npu", "Ascend910_9362", "A3"),
        ("npu", "Ascend_9362", "A3"),
        ("npu", "Ascend910_9363", "A3"),
        ("npu", "Ascend910_9372", "A3"),
        ("npu", "Ascend910_9381", "A3"),
        ("npu", "Ascend910_9382", "A3"),
        ("npu", "Ascend910_9391", "A3"),
        ("npu", "Ascend910_9392", "A3"),
        ("npu", "Ascend910_936", None),
        ("npu", "Ascend910_9382x", None),
        ("npu", "Ascend910C", "A3"),
        ("npu", "Ascend950PR_9599", "A5"),
        ("npu", "Ascend910", None),
    ],
)
def test_device_name_mapping(backend: str, name: str, expected: str | None) -> None:
    assert model_from_name(backend, name) == expected


@pytest.mark.parametrize("backend", list(SKUS))
def test_all_registered_targets_parse(backend: str) -> None:
    for sku in SKUS[backend]:
        assert parse_target(f"{backend}:{sku}") == Hardware(backend, (sku,))
    assert parse_target("host") == Hardware("host", ())


@pytest.mark.parametrize("target", ["cuda", "gpu:H100", "npu:H100", "cuda:A3", "cpu", ""])
def test_invalid_target_rejected(target: str) -> None:
    with pytest.raises(ValueError, match="Invalid test hardware"):
        parse_target(target)


@pytest.mark.parametrize(
    "names",
    [
        (),
        ("NVIDIA H100",),
        ("NVIDIA H800", "NVIDIA H800"),
        ("NVIDIA H100", "NVIDIA H800"),
        ("unknown", "unknown"),
    ],
)
def test_preflight_rejects_missing_insufficient_wrong_or_mixed_devices(
    names: tuple[str, ...],
) -> None:
    with pytest.raises(ValueError, match="Required cuda"):
        validate_inventory(Hardware("cuda", ("H100",), 2), DeviceInventory("cuda", names))


def test_preflight_accepts_visible_matching_devices() -> None:
    validate_inventory(
        Hardware("cuda", ("H100",), 2),
        DeviceInventory("cuda", ("NVIDIA H100", "NVIDIA H100")),
    )
    with pytest.raises(ValueError, match="Required npu"):
        validate_inventory(Hardware("npu", ("A3",)), DeviceInventory("cuda", ("NVIDIA H100",)))


def test_a3_preflight_accepts_board_aliases_and_rejects_mixed_generations() -> None:
    target = parse_target("npu:A3")
    validate_inventory(target, DeviceInventory("npu", ("Ascend910_9362", "Ascend_9362")))
    for other in ("Ascend910B2", "Ascend910"):
        with pytest.raises(ValueError, match="Required npu"):
            validate_inventory(target, DeviceInventory("npu", ("Ascend910_9362", other)))


def test_probe_uses_runtime_visible_indices_and_rejects_rocm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    names = ("NVIDIA H100", "NVIDIA H100")
    device = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: len(names),
        get_device_name=names.__getitem__,
    )
    version = SimpleNamespace(hip=None)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=device, version=version))
    assert probe_devices("cuda") == DeviceInventory("cuda", names)
    version.hip = "6.0"
    with pytest.raises(ValueError, match="ROCm"):
        probe_devices("cuda")
    version.hip = None
    device.is_available = lambda: False
    with pytest.raises(ValueError, match="No usable cuda"):
        probe_devices("cuda")


def test_npu_probe_loads_vendor_runtime_lazily(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    device = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        get_device_name=lambda index: "Ascend910_9391",
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(npu=device))
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    assert probe_devices("npu") == DeviceInventory("npu", ("Ascend910_9391",))


@pytest.fixture
def hardware_suite(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    from tests import hardware_plugin

    probes: list[str] = []

    def probe(backend: str) -> DeviceInventory:
        probes.append(backend)
        return DeviceInventory(backend, ("NVIDIA H100" if backend == "cuda" else "Ascend910C",))

    monkeypatch.setattr(hardware_plugin, "probe_devices", probe)
    pytester.makeconftest(
        'pytest_plugins = ("tests.hardware_plugin",)\n'
        "from tests.conftest import pytest_addoption, pytest_collection_modifyitems"
    )
    pytester.makepyfile("""
        import pytest

        @pytest.mark.cpu_test
        def test_host(): pass

        @pytest.mark.l2
        @pytest.mark.gpu_test
        def test_generic(): pass

        @pytest.mark.gpu_test
        @pytest.mark.skipif("False", reason="enabled")
        @pytest.mark.parametrize("model", [
            pytest.param("large", marks=[pytest.mark.H100, pytest.mark.cards_2]),
            pytest.param("small", marks=[pytest.mark.H100, pytest.mark.cards_1]),
            pytest.param("other", marks=pytest.mark.H800),
        ])
        def test_cuda(model): assert model in ("small", "other")

        @pytest.mark.npu_test
        @pytest.mark.A3
        def test_npu(): pass

        @pytest.mark.gpu_test
        @pytest.mark.H100
        @pytest.mark.cards_2
        @pytest.mark.parametrize("case", [
            pytest.param(0, marks=pytest.mark.skip(reason="disabled")),
            pytest.param(1, marks=pytest.mark.skipif("True", reason="conditional")),
            pytest.param(2, marks=pytest.mark.slow),
        ])
        def test_disabled(case): pytest.fail("requires two cards")
    """)
    return probes


def test_generic_count_accepts_unlisted_devices(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests import hardware_plugin

    inventory = DeviceInventory("cuda", ("NVIDIA L40S", "NVIDIA L40S"))
    monkeypatch.setattr(hardware_plugin, "probe_devices", lambda backend: inventory)
    pytester.makeconftest('pytest_plugins = ("tests.hardware_plugin",)')
    pytester.makepyfile("""
        import pytest

        @pytest.mark.gpu_test
        @pytest.mark.cards_2
        def test_generic(): pass

        @pytest.mark.gpu_test
        @pytest.mark.H100
        @pytest.mark.cards_2
        def test_specific(): pytest.fail("L40S is not H100")

        @pytest.mark.cpu_test
        @pytest.mark.mlu_test
        def test_mlu(): pytest.fail("must not be included in host selection")

        @pytest.mark.cpu_test
        def test_host(): pass
    """)
    pytester.runpytest("-m", "gpu_test and cards_2").assert_outcomes(
        passed=1, skipped=1, deselected=2
    )
    pytester.runpytest("--test-hardware=host").assert_outcomes(passed=1, deselected=3)


def test_native_and_target_selection(pytester: pytest.Pytester, hardware_suite: list[str]) -> None:
    pytester.runpytest("-m", "gpu_test and H100 and cards_1").assert_outcomes(
        passed=1, deselected=8
    )
    pytester.runpytest("--test-hardware=npu:A3").assert_outcomes(passed=2, deselected=7)
    pytester.runpytest("--test-hardware=cuda:H100", "-m", "l2").assert_outcomes(
        passed=1, deselected=8
    )
    pytester.runpytest("--test-hardware=cuda:H100").assert_outcomes(
        passed=3, skipped=4, deselected=2
    )
    assert hardware_suite == ["cuda", "npu", "cuda", "cuda"]


def test_skip_and_wrong_runner(pytester: pytest.Pytester, hardware_suite: list[str]) -> None:
    target = "--test-hardware=cuda:H100"
    pytester.runpytest(target, "--collect-only").assert_outcomes(deselected=2)
    result = pytester.runpytest(target, "-k", "host or disabled", "-rs")
    result.assert_outcomes(passed=1, skipped=3, deselected=5)
    for reason in ("disabled", "conditional", "need --run-slow"):
        assert reason in result.stdout.str()
    assert hardware_suite == []
    result = pytester.runpytest(target, "-k", "disabled", "--run-slow", "-rs")
    result.assert_outcomes(skipped=3, deselected=6)
    assert "2 cuda cards, 1 visible" in result.stdout.str()
    mismatch = pytester.runpytest("--test-hardware=cuda:H800", "-k", "generic")
    assert mismatch.ret == pytest.ExitCode.USAGE_ERROR


@pytest.fixture
def root_suite(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> pytest.Pytester:
    # Exercise plugin registration and per-parameter marks under the root conftest.
    monkeypatch.setenv("PYTHONPATH", str(REPO_ROOT), prepend=os.pathsep)
    suite = pytester.path / "tests"
    cases = suite / "ci"
    cases.mkdir(parents=True)
    shutil.copyfile(REPO_ROOT / "tests/conftest.py", suite / "conftest.py")
    shutil.copyfile(REPO_ROOT / "pyproject.toml", pytester.path / "pyproject.toml")
    (cases / "test_routes.py").write_text(
        """
import pytest
from tests import hardware_plugin
from tests.helpers.hardware import DeviceInventory

def probe(backend):
    names = ("Ascend910_9362", "Ascend910_9382") if backend == "npu" else ("NVIDIA H100",)
    return DeviceInventory(backend, names)

hardware_plugin.probe_devices = probe
pytestmark = pytest.mark.l1

@pytest.mark.cpu_test
def test_host(): pass

@pytest.mark.parametrize("backend", [
    pytest.param("cuda", marks=[pytest.mark.gpu_test, pytest.mark.H100, pytest.mark.cards_1]),
    pytest.param("npu", marks=[pytest.mark.npu_test, pytest.mark.A3, pytest.mark.cards_2]),
])
def test_variant(backend): assert backend == "npu"

@pytest.mark.npu_test
def test_generic_npu(): pass

@pytest.mark.gpu_test
def test_generic(): pytest.fail("wrong device reached the test")
""",
        encoding="utf-8",
    )
    (cases / "test_other_npu.py").write_text(
        """
import pytest

@pytest.mark.l1
@pytest.mark.npu_test
@pytest.mark.A2
def test_other_model(): pytest.fail("wrong NPU model selected")
""",
        encoding="utf-8",
    )
    return pytester


def test_root_keeps_native_npu_parameter(root_suite: pytest.Pytester) -> None:
    result = root_suite.runpytest_subprocess(
        "tests", "--strict-test-levels", "--test-hardware=npu:A3"
    )
    result.assert_outcomes(passed=3, deselected=3)
    assert "test_generic_npu PASSED" in result.stdout.str()
    assert "test_variant[npu] PASSED" in result.stdout.str()


def test_xdist_reports_wrong_runner(root_suite: pytest.Pytester) -> None:
    pytest.importorskip("xdist")
    result = root_suite.runpytest_subprocess("tests", "-n", "2", "--test-hardware=cuda:H800")
    log = result.stdout.str() + result.stderr.str()
    assert result.ret not in (pytest.ExitCode.OK, pytest.ExitCode.INTERNAL_ERROR)
    assert "INTERNALERROR" not in log
    assert "Hardware preflight failed" in log
    assert "H800" in log and "NVIDIA H100" in log
    assert "wrong device reached the test" not in log
