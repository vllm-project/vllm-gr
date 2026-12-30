# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Subprocess checks for backend infrastructure import isolation."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.helpers.paths import REPO_ROOT

pytestmark = pytest.mark.cpu_test

def _run_probe(code: str, out_path: Path, *args: str) -> dict[str, Any]:
    """Run an isolation probe script and load its JSON payload from ``out_path``."""
    result = subprocess.run(
        [sys.executable, "-c", code, str(out_path), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    data: dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8"))
    return data


def _phase_result(probe: dict[str, Any], phase: str) -> dict[str, Any]:
    """Return one phase payload or fail only the owning test on a recorded error."""
    data: dict[str, Any] = probe[phase]
    error = data.get("error")
    if error is not None:
        pytest.fail(f"Import-isolation probe phase {phase!r} failed:\n{error}")
    return data


_MAIN_PROBE_CODE = """
import importlib
import importlib.abc
import importlib.metadata
import json
import sys
import traceback
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

out_path = Path(sys.argv[1])
results = {}


def _run_phase(fn):
    try:
        return fn()
    except KeyboardInterrupt:
        raise
    except BaseException:
        return {"error": traceback.format_exc()}


def _phase_package_import():
    # Phase 1: top-level vllm_gr import must stay lightweight and run preflight before GRLLM.
    def unexpected_version(distribution):
        raise AssertionError(f"unexpected distribution lookup for {distribution}")

    with patch.object(importlib.metadata, "version", unexpected_version):
        import vllm_gr

    pkg = {
        "after_import_modules": sorted(sys.modules),
        "dir_has_grllm": "GRLLM" in dir(vllm_gr),
        "vars_has_grllm": "GRLLM" in vars(vllm_gr),
    }

    from vllm_gr import _env_check

    try:
        with patch.object(_env_check, "check_opencv_env", side_effect=RuntimeError("bad ABI")):
            try:
                vllm_gr.GRLLM
            except RuntimeError as exc:
                pkg["preflight_error"] = str(exc)
            else:
                raise AssertionError("preflight failure should stop the lazy import")
        pkg["after_failed_preflight_modules"] = sorted(sys.modules)
        pkg["vars_has_grllm_after_failure"] = "GRLLM" in vars(vllm_gr)

        frontend = ModuleType("vllm_gr.entrypoints.llm")
        frontend.GRLLM = object()
        sys.modules[frontend.__name__] = frontend
        with patch.object(_env_check, "check_opencv_env") as preflight:
            first = vllm_gr.GRLLM
            second = vllm_gr.GRLLM
            pkg["lazy_identity_ok"] = first is frontend.GRLLM and second is frontend.GRLLM
            preflight.assert_called_once_with()
            pkg["preflight_call_count"] = preflight.call_count
    finally:
        sys.modules.pop("vllm_gr.entrypoints.llm", None)
        vars(vllm_gr).pop("GRLLM", None)
    return pkg


def _phase_platforms_package():
    # Phase 2: vllm_gr.platforms and BUILTIN_PROBES must stay free of hardware modules.
    import vllm_gr.platforms

    platforms_pkg = {
        "after_platforms_modules": sorted(sys.modules),
    }
    from vllm_gr.platforms import BUILTIN_PROBES

    platforms_pkg["builtin_probes"] = sorted(BUILTIN_PROBES)
    platforms_pkg["after_builtin_probes_modules"] = sorted(sys.modules)
    return platforms_pkg


def _phase_runner_contracts():
    # Phase 3: runner contracts stay hardware-free (no torch or vllm).
    from vllm_gr.v1.worker import cuda, model_runner_contracts, runner
    from vllm_gr.v1.worker.cuda import v2

    return {
        "after_runner_contracts_modules": sorted(sys.modules),
        "cuda_pkg": cuda.__name__,
        "v2_pkg": v2.__name__,
        "is_worker_runner_patched_callable": callable(
            model_runner_contracts.is_worker_runner_patched
        ),
        "require_gr_runner_callable": callable(runner.require_gr_runner),
    }


def _phase_workspace_v2():
    # Phase 4: shared workspace and V2 patch modules must not import V1 integration.
    blocked_packages = ("vllm_gr.platforms.npu.worker", "vllm_gr.platforms.npu.model_runner")
    mod_names = (
        "vllm_gr.v1.worker.model_runner_patch",
        "vllm_gr.v1.worker.cuda.gpu_postprocess_workspace",
        "vllm_gr.v1.worker.cuda.v2.gpu_model_runner_v2_patch",
    )

    def forbidden(name):
        return name == "vllm_gr.v1.worker.model_runner_common" or any(
            name == package or name.startswith(package + ".") for package in blocked_packages
        )

    preexisting = [name for name in sys.modules if forbidden(name)]
    if preexisting:
        err = f"AssertionError: forbidden modules already loaded: {preexisting}"
        return {mod_name: {"error": err} for mod_name in mod_names}

    class RejectInactiveIntegration(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if forbidden(fullname):
                raise AssertionError(f"unexpected integration dependency: {fullname}")

    finder = RejectInactiveIntegration()
    sys.meta_path.insert(0, finder)
    workspace_v2_modules = {}
    try:
        for mod_name in mod_names:
            try:
                importlib.import_module(mod_name)
                workspace_v2_modules[mod_name] = {"modules": sorted(sys.modules)}
            except KeyboardInterrupt:
                raise
            except BaseException:
                workspace_v2_modules[mod_name] = {"error": traceback.format_exc()}
    finally:
        sys.meta_path.remove(finder)
    return workspace_v2_modules


def _phase_platform_resolution():
    # Phase 5: platform resolution for CUDA, unmatched OOT musa, and both MUSA classes.
    import vllm.platforms as native
    import vllm_gr.platforms
    from tests.helpers.native_platform import native_platform
    from vllm_gr.platforms import UnsupportedBackendError, get_current_gr_platform
    from vllm_gr.v1.worker.prefill_graph_runner import (
        get_active_v1_prefill_graph_runner_cls,
    )

    native.current_platform = native_platform("CUDA", "cuda")
    cuda_backend_id = get_current_gr_platform().backend_id
    cuda_modules = sorted(sys.modules)

    native.current_platform = native_platform("OOT", "musa")
    try:
        get_current_gr_platform()
    except UnsupportedBackendError:
        oot_musa_rejected = True
    else:
        oot_musa_rejected = False
    oot_musa_modules = sorted(sys.modules)

    oot_platform_cls = type(native.current_platform)
    musa_results = {}
    for platform_name in ("MtmlMUSAPlatform", "NonMtmlMUSAPlatform"):
        try:
            for cached in (
                "vllm_gr.platforms.musa.platform",
                "vllm_gr.platforms.musa",
                "vllm_musa.platform",
                "vllm_musa",
            ):
                sys.modules.pop(cached, None)
            if hasattr(vllm_gr.platforms, "musa"):
                delattr(vllm_gr.platforms, "musa")

            package = ModuleType("vllm_musa")
            native_module = ModuleType("vllm_musa.platform")
            native_module.MUSAPlatformBase = type(
                "MUSAPlatformBase",
                (oot_platform_cls,),
                {"device_type": "musa", "__module__": native_module.__name__},
            )
            native_module.MUSAPlatform = type(
                platform_name,
                (native_module.MUSAPlatformBase,),
                {"__module__": native_module.__name__},
            )
            sys.modules[package.__name__] = package
            sys.modules[native_module.__name__] = native_module

            native.current_platform = native_module.MUSAPlatform()
            platform = get_current_gr_platform()
            try:
                get_active_v1_prefill_graph_runner_cls()
            except NotImplementedError as exc:
                prefill_error = str(exc)
            else:
                prefill_error = None
            musa_results[platform_name] = {
                "backend_id": platform.backend_id,
                "isinstance_native": isinstance(platform, native_module.MUSAPlatform),
                "worker_cls": platform.get_gr_worker_cls(),
                "modules": sorted(sys.modules),
                "prefill_error": prefill_error,
            }
        except KeyboardInterrupt:
            raise
        except BaseException:
            musa_results[platform_name] = {"error": traceback.format_exc()}

    return {
        "cuda_backend_id": cuda_backend_id,
        "cuda_modules": cuda_modules,
        "oot_musa_rejected": oot_musa_rejected,
        "oot_musa_modules": oot_musa_modules,
        "musa": musa_results,
    }


results["package_import"] = _run_phase(_phase_package_import)
results["platforms_package"] = _run_phase(_phase_platforms_package)
results["runner_contracts"] = _run_phase(_phase_runner_contracts)
results["workspace_v2_modules"] = _phase_workspace_v2()
results["platform_resolution"] = _run_phase(_phase_platform_resolution)

out_path.write_text(json.dumps(results), encoding="utf-8")
"""

_SHARED_EXECUTION_PROBE_CODE = """
import importlib
import importlib.abc
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path
from unittest.mock import patch

out_path = Path(sys.argv[1])
results = {}


def _run_phase(fn):
    try:
        return fn()
    except KeyboardInterrupt:
        raise
    except BaseException:
        return {"error": traceback.format_exc()}


def _phase_shared_execution():
    # Phase 1: shared execution modules must not pull in any platform implementation.
    orig_autoload = os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD")
    orig_plugins = os.environ.get("VLLM_PLUGINS")
    orig_find_spec = importlib.util.find_spec

    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    os.environ["VLLM_PLUGINS"] = ""

    def _hide_accelerator_probes(name, *args, **kwargs):
        if name in ("torch_npu", "torch_mlu", "triton", "pytorch-triton-xpu"):
            return None
        return orig_find_spec(name, *args, **kwargs)

    importlib.util.find_spec = _hide_accelerator_probes
    try:
        for suffix in (
            "worker.gr_execution",
            "worker.model_runner_common",
            "worker.model_runner_patch",
            "worker.gr_startup",
            "worker.runner",
            "engine.worker_readiness",
        ):
            importlib.import_module("vllm_gr.v1." + suffix)
        return {"modules": sorted(sys.modules)}
    finally:
        importlib.util.find_spec = orig_find_spec
        if orig_autoload is None:
            os.environ.pop("TORCH_DEVICE_BACKEND_AUTOLOAD", None)
        else:
            os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = orig_autoload
        if orig_plugins is None:
            os.environ.pop("VLLM_PLUGINS", None)
        else:
            os.environ["VLLM_PLUGINS"] = orig_plugins


def _phase_full_logits_plugin_init():
    # Phase 2: full-logits plugin initialization must skip sliced-logits imports.
    blocked = (
        "vllm_gr.v1.worker.sliced_logits_patch",
        "vllm_gr.ops.sliced_logits",
    )
    assert not any(name in sys.modules for name in blocked)

    class RejectSlicedLogits(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname in blocked:
                raise AssertionError(f"full-logits plugin attempted to import {fullname}")

    finder = RejectSlicedLogits()
    sys.meta_path.insert(0, finder)
    try:
        from vllm_gr.platforms.interface import GRPlatform
        from vllm_gr.plugin import initialize_runtime

        class FullLogitsPlatform(GRPlatform):
            enable_sliced_logits_patch = False

            def check_environment(self):
                return {}

        with patch("vllm_gr.platforms.get_current_gr_platform", return_value=FullLogitsPlatform()):
            state = initialize_runtime()
        return {
            "batch_and_fork_status": state["patches"]["batch_and_fork"],
            "modules": sorted(sys.modules),
        }
    finally:
        sys.meta_path.remove(finder)


results["shared_execution"] = _run_phase(_phase_shared_execution)
results["full_logits_plugin_init"] = _run_phase(_phase_full_logits_plugin_init)

out_path.write_text(json.dumps(results), encoding="utf-8")
"""


@pytest.fixture(scope="session")  # type: ignore[misc]
def _import_isolation_probe(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    out_path = tmp_path_factory.mktemp("import_probe") / "results.json"
    return _run_probe(_MAIN_PROBE_CODE, out_path)


@pytest.fixture(scope="session")  # type: ignore[misc]
def _shared_execution_and_full_logits_probe(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, Any]:
    out_path = tmp_path_factory.mktemp("shared_exec_probe") / "results.json"
    return _run_probe(_SHARED_EXECUTION_PROBE_CODE, out_path)


@pytest.mark.l1  # type: ignore[misc]
def test_package_import_defers_runtime_checks_and_runs_opencv_before_grllm(
    _import_isolation_probe: dict[str, Any],
) -> None:
    pkg = _phase_result(_import_isolation_probe, "package_import")
    after_import = set(pkg["after_import_modules"])
    assert "vllm" not in after_import
    assert "torch" not in after_import
    assert pkg["dir_has_grllm"]
    assert not pkg["vars_has_grllm"]
    assert pkg["preflight_error"] == "bad ABI"
    assert "vllm_gr.entrypoints.llm" not in set(pkg["after_failed_preflight_modules"])
    assert not pkg["vars_has_grllm_after_failure"]
    assert pkg["lazy_identity_ok"]
    assert pkg["preflight_call_count"] == 1


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "platform_name", ["MtmlMUSAPlatform", "NonMtmlMUSAPlatform"]
)
def test_platform_package_and_builtins_do_not_load_hardware_modules(
    _import_isolation_probe: dict[str, Any],
    platform_name: str,
) -> None:
    platforms_pkg = _phase_result(_import_isolation_probe, "platforms_package")
    after_platforms = set(platforms_pkg["after_platforms_modules"])
    assert "vllm_gr.config.parser" not in after_platforms
    assert "vllm_gr.config.models" not in after_platforms
    for module_name in (
        "torch_npu",
        "torch_mlu",
        "vllm_ascend",
        "vllm_mlu",
        "vllm_musa",
        "vllm_gr.platforms.mlu.platform",
        "vllm_gr.platforms.musa.platform",
        "vllm_gr.v1.worker.mlu.worker",
        "vllm_gr.v1.attention.backends.beam_attn_gpu",
        "vllm_gr.platforms.npu.runtime",
        "vllm_gr.platforms.npu.kv_cache",
        "vllm_gr.platforms.npu.model_runner",
    ):
        assert module_name not in after_platforms, module_name

    assert set(platforms_pkg["builtin_probes"]) == {"cuda", "rocm", "ascend", "musa", "mlu"}
    assert "torch_npu" not in set(platforms_pkg["after_builtin_probes_modules"])

    resolution = _phase_result(_import_isolation_probe, "platform_resolution")
    assert resolution["cuda_backend_id"] == "cuda"
    cuda_modules = set(resolution["cuda_modules"])
    assert "vllm_gr.platforms.npu.gr_platform" not in cuda_modules
    assert not any(name.startswith("vllm_gr.platforms.mlu") for name in cuda_modules)
    assert not any(name.startswith("vllm_gr.v1.worker.mlu") for name in cuda_modules)
    assert "vllm_musa" not in cuda_modules
    assert "vllm_gr.platforms.musa.platform" not in cuda_modules

    assert resolution["oot_musa_rejected"], (
        "A device name alone must not match the native MUSA platform"
    )
    assert "vllm_musa" not in set(resolution["oot_musa_modules"])

    musa = resolution["musa"][platform_name]
    if "error" in musa:
        pytest.fail(f"MUSA platform probe for {platform_name} failed:\n{musa['error']}")
    assert musa["backend_id"] == "musa"
    assert musa["isinstance_native"]
    assert musa["worker_cls"] == "vllm_gr.v1.worker.musa.worker.MUSAGRWorker"
    assert "vllm_gr.v1.worker.musa" not in set(musa["modules"])
    assert musa["prefill_error"] is not None, (
        "MUSA prefill graph runner must fail with a migration message"
    )
    assert "not migrated" in musa["prefill_error"]


@pytest.mark.l1  # type: ignore[misc]
def test_obsolete_installed_entry_point_cannot_replace_native_cuda(tmp_path: Path) -> None:
    # Reproduce an environment that still contains a distribution from the
    # retired plugin system. Its broken import must be irrelevant to selection.
    dist = tmp_path / "stale_gr_plugin-1.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Name: stale-gr-plugin\nVersion: 1.0\n", encoding="utf-8")
    (dist / "entry_points.txt").write_text(
        "[vllm_gr.platform_backends]\ncuda = missing_plugin:replacement\n",
        encoding="utf-8",
    )
    code = """
import os
import sys
from importlib import metadata
from unittest.mock import patch

sys.path.insert(0, sys.argv[1])
assert any(entry.value == "missing_plugin:replacement" for entry in
           metadata.entry_points(group="vllm_gr.platform_backends"))
from tests.helpers.native_platform import native_platform
import vllm.platforms as native
native.current_platform = native_platform("CUDA", "cuda")
os.environ["VLLM_GR_BACKEND"] = "old-replacement"
os.environ["VLLM_GR_DISABLE_BUILTIN_BACKENDS"] = "cuda"

installed_entry_points = metadata.entry_points
def current_group_only(*, group):
    assert group == "vllm_gr.platform_plugins", group
    return installed_entry_points(group=group)
with patch.object(metadata, "entry_points", side_effect=current_group_only):
    from vllm_gr.platforms import get_current_gr_platform

    assert type(get_current_gr_platform()).__module__ == "vllm_gr.platforms.cuda.platform"
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.l1  # type: ignore[misc]
def test_cuda_plugin_initialization_does_not_import_ascend() -> None:
    project_root = REPO_ROOT
    code = """
import sys
from unittest.mock import patch

# On Ascend images, importing torch autoloads the torch_npu device backend
# (torch >= 2.10 entry-point auto-loading) and importing vllm activates the
# vendor ascend platform plugin during platform detection. Those vendor
# imports are properties of the machine image, not of vllm-gr's backend
# selection, so they cannot be forbidden here. The enforceable isolation
# contract is that vllm-gr's own Ascend integration stays unloaded while the
# CUDA integration initializes.
blocked = (
    "vllm_gr.platforms.npu.runtime",
    "vllm_gr.platforms.npu.spawn_patch",
    "vllm_gr.platforms.npu.kv_cache",
    "vllm_gr.platforms.npu.model_runner",
    "vllm_gr.platforms.mlu.platform",
    "vllm_gr.platforms.mlu.config_patch",
    "vllm_gr.v1.worker.mlu.worker",
)

def reject_ascend(event, args):
    # Metadata probes (find_spec) are allowed; importing the GR Ascend
    # integration is not.
    if event == "import" and args[0] in blocked:
        raise AssertionError(f"unselected backend imported: {args[0]}")

sys.addaudithook(reject_ascend)
import vllm.platforms
from tests.helpers.cuda_platform import CudaGRPlatform
from vllm.platforms.cuda import CudaPlatform

# The real CUDA class provides concrete methods needed during vLLM startup.
platform = CudaPlatform()
assert isinstance(platform, CudaGRPlatform.native_platform_type)
if not __import__("torch").cuda.is_available():
    # No device is visible on host-only builds. Stub the capability on the
    # class: initialize_runtime installs the GR platform instance as
    # current_platform, and that instance inherits the stub through the MRO.
    CudaPlatform.get_device_capability = classmethod(
        lambda *args, **kwargs: None
    )

# vllm's fused-MoE import chain resolves CUTLASS support at module import
# through current_platform. Import it while the native platform is still
# selected: CUDA hosts provide the compiled op for the probe, and every
# other host short-circuits on is_cuda() == False. After the CUDA platform
# switch below, the cached modules need no re-execution, so a host whose
# vllm build lacks CUDA ops (an Ascend image) cannot crash in the probe.
import vllm.v1.core.sched.scheduler  # noqa: F401

vllm.platforms.current_platform = platform

from vllm_gr.platforms import compat
from vllm_gr.plugin import initialize_runtime

# The subprocess simulates CUDA on hosts with different vendor wheel metadata.
# Keep the real initialization and version checks, but supply CUDA's vLLM pin.
installed_version = compat.installed_version

def cuda_version(distribution):
    if distribution == "vllm":
        return compat.SUPPORTED_VLLM_VERSION
    return installed_version(distribution)

with patch.object(compat, "installed_version", side_effect=cuda_version):
    first = initialize_runtime()
    assert first["patch_count"] > 0, first
    assert set(first["patches"].values()) == {"applied"}, first
    second = initialize_runtime()
    assert second["patch_count"] == 0, second
    assert set(second["patches"].values()) == {"already_applied"}, second
assert not any(name in sys.modules for name in blocked)
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=project_root,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.l1  # type: ignore[misc]
def test_full_logits_plugin_initialization_skips_sliced_logits_imports(
    _shared_execution_and_full_logits_probe: dict[str, Any],
) -> None:
    result = _phase_result(_shared_execution_and_full_logits_probe, "full_logits_plugin_init")
    assert result["batch_and_fork_status"] in ("applied", "already_applied")
    blocked = (
        "vllm_gr.v1.worker.sliced_logits_patch",
        "vllm_gr.ops.sliced_logits",
    )
    loaded = set(result["modules"])
    assert not any(name in loaded for name in blocked)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "module_name",
    [
        "vllm_gr.v1.worker.cuda.gpu_postprocess_workspace",
        "vllm_gr.v1.worker.cuda.v2.gpu_model_runner_v2_patch",
        "vllm_gr.v1.worker.model_runner_patch",
    ],
)
def test_shared_workspace_and_v2_do_not_import_v1_integration(
    _import_isolation_probe: dict[str, Any],
    module_name: str,
) -> None:
    blocked_packages = ("vllm_gr.platforms.npu.worker", "vllm_gr.platforms.npu.model_runner")

    def forbidden(name: str) -> bool:
        return name == "vllm_gr.v1.worker.model_runner_common" or any(
            name == package or name.startswith(package + ".") for package in blocked_packages
        )

    result = _import_isolation_probe["workspace_v2_modules"][module_name]
    if "error" in result:
        pytest.fail(f"Import-isolation probe for {module_name!r} failed:\n{result['error']}")
    loaded = set(result["modules"])
    assert not any(forbidden(name) for name in loaded)


@pytest.mark.l1  # type: ignore[misc]
def test_runner_contracts_import_stays_hardware_free(
    _import_isolation_probe: dict[str, Any],
) -> None:
    contracts = _phase_result(_import_isolation_probe, "runner_contracts")
    loaded = set(contracts["after_runner_contracts_modules"])
    cuda_pkg = contracts["cuda_pkg"]
    v2_pkg = contracts["v2_pkg"]
    for package_name in (cuda_pkg, v2_pkg):
        assert not any(
            name.startswith(package_name + ".") and (package_name != cuda_pkg or name != v2_pkg)
            for name in loaded
        )
    assert not any(name.startswith("vllm_gr.v1.worker.cuda.v1") for name in loaded)
    assert contracts["is_worker_runner_patched_callable"]
    assert contracts["require_gr_runner_callable"]
    for name in (
        "torch",
        "vllm",
        "torch_npu",
        "vllm_ascend",
        "vllm_gr.v1.worker.model_runner_common",
        "vllm_gr.v1.worker.cuda.v2.gpu_model_runner_v2_patch",
    ):
        assert name not in loaded, name


@pytest.mark.l1  # type: ignore[misc]
def test_shared_execution_imports_no_platform_implementation(
    _shared_execution_and_full_logits_probe: dict[str, Any],
) -> None:
    loaded = _phase_result(_shared_execution_and_full_logits_probe, "shared_execution")["modules"]
    unexpected = [
        name
        for name in loaded
        if name.startswith(
            (
                "vllm_gr.v1.worker.cuda.",
                "vllm_gr.platforms.npu.",
                "vllm_gr.v1.worker.mlu.",
                "vllm_gr.platforms.mlu",
            )
        )
        or name.partition(".")[0] in ("torch_npu", "torch_mlu", "vllm_mlu")
    ]
    assert not unexpected, unexpected
