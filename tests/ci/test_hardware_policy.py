# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""Host policy tests: selection, legacy compatibility, and preflight failures."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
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
        ("npu", "Ascend910_9599", "A5"),
        ("npu", "Ascend910_95", None),
        ("npu", "Ascend910_9599x", None),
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


def test_a5_alias_in_native_and_target_selection(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests import hardware_plugin

    pytester.makeconftest('pytest_plugins = ("tests.hardware_plugin",)')
    pytester.makepyfile("""
        import pytest

        @pytest.mark.npu_test
        @pytest.mark.A5
        def test_a5(): pass
    """)
    inventory = DeviceInventory("npu", ("Ascend910_9599",))
    monkeypatch.setattr(hardware_plugin, "probe_devices", lambda backend: inventory)
    pytester.runpytest("-m", "npu_test and A5").assert_outcomes(passed=1)
    pytester.runpytest("--test-hardware=npu:A5").assert_outcomes(passed=1)
    for name in ("Ascend910_9362", "Ascend910_9099"):
        inventory = DeviceInventory("npu", (name,))
        pytester.runpytest("-m", "npu_test and A5").assert_outcomes(skipped=1)
        assert pytester.runpytest("--test-hardware=npu:A5").ret == pytest.ExitCode.USAGE_ERROR


def test_probe_uses_runtime_visible_indices_and_rejects_rocm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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


@pytest.mark.parametrize("source", ["env", "file"])
@pytest.mark.parametrize("device,target", [("cuda", "npu:A2"), ("npu", "cuda:H100")])
def test_runner_rejects_indirect_target(
    root_suite: pytest.Pytester,
    ascend_suite: pytest.Pytester,
    source: str,
    device: str,
    target: str,
) -> None:
    if source == "file" and pytest.version_tuple < (8, 2):
        pytest.skip("pytest added @file arguments in 8.2")
    env = {
        **os.environ,
        "VLLM_GR_TARGET_DEVICE": device,
        "PATH": os.path.dirname(sys.executable) + os.pathsep + os.environ["PATH"],
    }
    option = f"--test-hardware={target}"
    args = ["bash", str(REPO_ROOT / "tools/ci/run_test_level.sh"), "l1"]
    if source == "env":
        env["PYTEST_ADDOPTS"] = option
    else:
        env.pop("PYTEST_ADDOPTS", None)
        (root_suite.path / "hardware.args").write_text(option + "\n", encoding="utf-8")
        args.append("@hardware.args")
    result = subprocess.run(
        args, cwd=root_suite.path, env=env, text=True, capture_output=True, check=False
    )
    assert result.returncode == pytest.ExitCode.USAGE_ERROR, result.stdout + result.stderr
    assert device in result.stderr and target in result.stderr


@pytest.mark.parametrize("target", ["cuda:H100", "npu:A3"])
def test_invalid_model_rejected_before_deselection(
    root_suite: pytest.Pytester, target: str
) -> None:
    suite = root_suite.path / "tests/e2e"
    suite.mkdir()
    shutil.copyfile(REPO_ROOT / "tests/e2e/conftest.py", suite / "conftest.py")
    case = suite / "test_model.py"
    # The directory conftest supplies gpu_test. Neither target selects the invalid pair.
    case.write_text("import pytest\n@pytest.mark.A3\ndef test_model(): pass\n", encoding="utf-8")
    result = root_suite.runpytest_subprocess("tests", "--collect-only", f"--test-hardware={target}")
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    assert "test_model" in result.stderr.str() and "A3" in result.stderr.str()
    case.write_text("import pytest\n@pytest.mark.H100\ndef test_model(): pass\n", encoding="utf-8")
    valid = root_suite.runpytest_subprocess("tests", "--collect-only", f"--test-hardware={target}")
    assert valid.ret == pytest.ExitCode.OK


def test_xdist_reports_wrong_runner(root_suite: pytest.Pytester) -> None:
    pytest.importorskip("xdist")
    result = root_suite.runpytest_subprocess("tests", "-n", "2", "--test-hardware=cuda:H800")
    log = result.stdout.str() + result.stderr.str()
    assert result.ret not in (pytest.ExitCode.OK, pytest.ExitCode.INTERNAL_ERROR)
    assert "INTERNALERROR" not in log
    assert "Hardware preflight failed" in log
    assert "H800" in log and "NVIDIA H100" in log
    assert "wrong device reached the test" not in log


@pytest.fixture
def ascend_suite(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> pytest.Pytester:
    monkeypatch.setenv("PYTHONPATH", str(REPO_ROOT), prepend=os.pathsep)
    suite = pytester.path / "tests/ascend"
    suite.mkdir(parents=True)
    shutil.copyfile(REPO_ROOT / "tests/ascend/pytest.ini", suite / "pytest.ini")
    (suite / "test_routes.py").write_text(
        """
import pytest

@pytest.mark.l1
@pytest.mark.cpu_test
def test_host(): pass

@pytest.mark.l2
@pytest.mark.npu_test
@pytest.mark.A3
@pytest.mark.cards_2
def test_two_cards(): pass

@pytest.mark.l2
@pytest.mark.npu_test
def test_generic(): pass
""",
        encoding="utf-8",
    )
    return pytester


@pytest.mark.parametrize("target", ["host", "npu:A2"])
def test_standalone_ascend_strict_selection(ascend_suite: pytest.Pytester, target: str) -> None:
    result = ascend_suite.runpytest_subprocess(
        "-c",
        "tests/ascend/pytest.ini",
        "-p",
        "tests.level_plugin",
        "-p",
        "tests.hardware_plugin",
        "--strict-test-levels",
        f"--test-hardware={target}",
        "--collect-only",
        "-q",
        "tests/ascend",
    )
    assert result.ret == pytest.ExitCode.OK
    output = result.stdout.str()
    assert "test_host" in output and "test_two_cards" not in output
    assert ("test_generic" in output) == (target == "npu:A2")
    if target == "host":
        ascend_suite.runpytest_subprocess(
            "-c",
            "tests/ascend/pytest.ini",
            "-p",
            "tests.level_plugin",
            "-p",
            "tests.hardware_plugin",
            "--test-hardware=host",
            "tests/ascend",
        ).assert_outcomes(passed=1, deselected=2)


@pytest.mark.skipif(sys.platform != "linux", reason="Native Ascend runner uses Bash")
def test_ascend_level_runner_collects_marked_case(ascend_suite: pytest.Pytester) -> None:
    result = subprocess.run(
        [
            "bash",
            str(REPO_ROOT / "tools/ci/run_test_level.sh"),
            "l2",
            "--test-hardware=npu:A3",
            "--collect-only",
            "-q",
        ],
        cwd=ascend_suite.path,
        env={
            **os.environ,
            "VLLM_GR_TARGET_DEVICE": "npu",
            "PATH": os.path.dirname(sys.executable) + os.pathsep + os.environ["PATH"],
        },
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "test_two_cards" in result.stdout


@pytest.mark.skipif(sys.platform != "linux", reason="Native Ascend runner uses Bash")
@pytest.mark.parametrize("selector", [(), ("--test-hardware=npu:A2",)])
def test_npu_l3_wheel_extensions_import_under_spawn(
    ascend_suite: pytest.Pytester, selector: tuple[str, ...]
) -> None:
    root = ascend_suite.path
    for name in (
        "tools/ci/run_npu_wheel_tests.sh",
        "tests/ascend/test_installed_gr_runtime.py",
        "tests/__init__.py",
        "tests/level_plugin.py",
        "tests/level_policy.py",
        "tests/level_inventory.json",
        "tests/hardware_plugin.py",
        "tests/helpers/__init__.py",
        "tests/helpers/hardware.py",
    ):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO_ROOT / name, root / name)
    # Exercise both real pytest processes, stubbing only the pip packaging steps.
    python = root / "python3"
    python.write_text(
        '#!/usr/bin/env bash\nif [[ "$2" == pip ]]; then exit 0; fi\nexec "$REAL_PYTHON" "$@"\n',
        encoding="utf-8",
    )
    python.chmod(0o755)
    # Resolve the same qualified names the two test bodies pass to GRLLM.
    # A pytest-only sys.modules entry is invisible to an EngineCore spawn.
    with (root / "tests/ascend/test_installed_gr_runtime.py").open("a", encoding="utf-8") as f:
        f.write("""
import multiprocessing
import pkgutil
import sys
from pathlib import Path
from tests import hardware_plugin

checkout = Path(os.environ["ONEREC_MODEL"])
assert checkout not in [Path(entry).resolve() for entry in sys.path]
assert not Path(hardware_plugin.__file__).resolve().is_relative_to(checkout)
if multiprocessing.parent_process() is None:
    names = [f"{__name__}.RuntimeIdentityExtension", f"{__name__}.UserKVTraceExtension"]
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        resolved = pool.map_async(pkgutil.resolve_name, names).get(timeout=30)
    assert resolved == [RuntimeIdentityExtension, UserKVTraceExtension]
""")
    result = subprocess.run(
        [
            "bash",
            str(REPO_ROOT / "tools/ci/run_test_level.sh"),
            "l3",
            "--collect-only",
            "-q",
            *selector,
        ],
        cwd=root,
        env={
            **os.environ,
            "VLLM_GR_TARGET_DEVICE": "npu",
            "ONEREC_MODEL": str(root),
            "REAL_PYTHON": sys.executable,
            "PYTHONPATH": str(root),
            "PATH": str(root) + os.pathsep + os.environ["PATH"],
        },
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "::test_installed_onerec_gr_runtime" in result.stdout
    assert "::test_installed_onerec_user_kv_graph" in result.stdout


def test_dual_platform_selection_uses_one_backend(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests import hardware_plugin

    probes = []

    def probe(backend: str) -> DeviceInventory:
        probes.append(backend)
        names = ("NVIDIA H100",) if backend == "cuda" else ("Ascend910B3",) * 2
        return DeviceInventory(backend, names)

    monkeypatch.setenv("VLLM_GR_TARGET_DEVICE", "cuda")
    monkeypatch.setattr(hardware_plugin, "probe_devices", probe)
    gpu = SimpleNamespace(is_available=lambda: True, get_device_name=lambda: "NVIDIA H100")
    npu = SimpleNamespace(is_available=lambda: True, get_device_name=lambda: "Ascend910B3")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=gpu, npu=npu))
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu=npu))
    pytester.makeconftest('pytest_plugins = ("tests.hardware_plugin",)')
    pytester.makepyfile("""
        import pytest
        from tests.e2e.test_onerec_video_benchmark import detect_accelerator

        @pytest.fixture(scope="module")
        def shared_device():
            return detect_accelerator()

        @pytest.mark.gpu_test
        @pytest.mark.npu_test
        @pytest.mark.cards_2
        def test_dual(shared_device):
            assert shared_device == detect_accelerator() == ("npu", "Ascend910B3")
    """)
    result = pytester.runpytest("-m", "gpu_test and cards_2", "-rs")
    result.assert_outcomes(skipped=1)
    assert "requires 2 cuda cards, 1 visible" in result.stdout.str()
    assert probes == ["cuda"]
    pytester.runpytest("--test-hardware=npu:A2").assert_outcomes(passed=1)
    assert probes == ["cuda", "npu"]
    assert os.environ["VLLM_GR_TARGET_DEVICE"] == "cuda"
