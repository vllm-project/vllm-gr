# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Exercise the shell gate without selecting real accelerator devices."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pytest
import regex as re

from tests.helpers.paths import REPO_ROOT

ROOT = REPO_ROOT


@unittest.skipUnless(shutil.which("bash"), "Bash is required for shell-gate controls")
class TestNPUGateRuntime(unittest.TestCase):
    def run_gate(
        self,
        *,
        npu: bool,
        runtime_status: int = 0,
        extra_args: list[str] | None = None,
    ) -> tuple[int, str, list[str]]:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trace = root / "trace"
            files = {
                "tools/run_test.sh": (ROOT / "tools/run_test.sh").read_text(),
                "tools/devices/resource.sh": (
                    f"npu_state={'true' if npu else 'false'}\n"
                    'get_gpu() { echo device >> "$GATE_TRACE"; echo 0; }\n'
                    # run_test.sh runs the visibility parser check on every path,
                    # so the stand-in must honor the same parsing contract.
                    "_cuda_device_indices() {\n"
                    # One event per gate run: the first call is the parser check.
                    '    [ -e "$GATE_TRACE.indices" ] || {\n'
                    '        echo indices >> "$GATE_TRACE"\n'
                    '        : > "$GATE_TRACE.indices"\n'
                    "    }\n"
                    "    local n=$1\n"
                    '    if [ -z "${CUDA_VISIBLE_DEVICES+x}" ]; then\n'
                    "        seq 0 $((n - 1))\n"
                    "        return 0\n"
                    "    fi\n"
                    '    [ -n "$CUDA_VISIBLE_DEVICES" ] || return 1\n'
                    "    case $CUDA_VISIBLE_DEVICES in *[!0-9,]*) return 1 ;; esac\n"
                    "    local IFS=',' i\n"
                    "    for i in $CUDA_VISIBLE_DEVICES; do\n"
                    '        [ "$i" -lt "$n" ] && echo "$i"\n'
                    "    done\n"
                    "    return 0\n"
                    "}\n"
                    'python3() { echo "runtime:$*" >> "$GATE_TRACE"; '
                    'return "$RUNTIME_STATUS"; }\n'
                    'pre-commit() { echo cuda-tests >> "$GATE_TRACE"; }\n'
                ),
                "tests/development/test_resource.sh": (
                    '#!/bin/bash\necho resources >> "$GATE_TRACE"\n'
                ),
                "tools/pre_commit/run_tests.sh": (
                    '#!/bin/bash\necho "pytest:$VLLM_GR_TARGET_DEVICE" >> "$GATE_TRACE"\n'
                ),
                "tools/ci/run_native_npu_tests.sh": (
                    "#!/bin/bash\n"
                    '[[ "$VLLM_GR_TARGET_DEVICE" == npu && '
                    '"$VLLM_PLUGINS" == vllm_gr,vllm_gr_ascend ]] || exit 1\n'
                    'echo "native:$1:${ASCEND_RT_VISIBLE_DEVICES:-}" >> "$GATE_TRACE"\n'
                    'if [[ "$RUNTIME_STATUS" != 0 ]]; then\n'
                    '    echo "matching native environment required" >&2\n'
                    '    exit "$RUNTIME_STATUS"\n'
                    "fi\n"
                ),
                "tools/packaging/run_wheel_smoke_test.sh": (
                    "#!/bin/bash\n"
                    'if [[ "$VLLM_GR_TARGET_DEVICE" == npu ]]; then\n'
                    '    device="$ASCEND_RT_VISIBLE_DEVICES"\n'
                    "else\n"
                    '    device="$CUDA_VISIBLE_DEVICES"\n'
                    "fi\n"
                    'echo "wheel:$VLLM_GR_TARGET_DEVICE:$device:$*" >> "$GATE_TRACE"\n'
                ),
            }
            for name, contents in files.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(contents, encoding="utf-8", newline="\n")
                path.chmod(0o755)
            env = os.environ.copy()
            env.pop("CONDA_PREFIX", None)
            env.pop("VLLM_GR_TARGET_DEVICE", None)
            env.pop("VLLM_PLUGINS", None)
            env.pop("ASCEND_RT_VISIBLE_DEVICES", None)
            env.pop("LD_LIBRARY_PATH", None)
            env.pop("ASCEND_HOME_PATH", None)
            env.update(
                GATE_TRACE=trace.as_posix(),
                RUNTIME_STATUS=str(runtime_status),
                ASCEND_TOOLKIT_HOME=(root / "toolkit").as_posix(),
            )
            result = subprocess.run(
                ["bash", "tools/run_test.sh", *(extra_args or [])],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                check=False,
                timeout=20,
            )
            events = trace.read_text().splitlines() if trace.exists() else []
            return result.returncode, result.stderr, events

    def test_wrong_npu_runtime_stops_before_resources_and_pytest(self) -> None:
        code, error, events = self.run_gate(npu=True, runtime_status=1)
        self.assertNotEqual(code, 0)
        self.assertIn("matching native environment", error)
        self.assertEqual(events, ["native:ready:"])

    def test_matching_npu_runtime_reaches_tests_with_explicit_target(self) -> None:
        code, error, events = self.run_gate(npu=True)
        self.assertEqual(code, 0, error)
        self.assertEqual(events, ["native:ready:"])

    def test_cuda_gate_does_not_require_an_ascend_runtime(self) -> None:
        code, error, events = self.run_gate(npu=False, runtime_status=1)
        self.assertEqual(code, 0, error)
        self.assertEqual(events, ["indices", "resources", "device", "cuda-tests"])

    def test_explicit_device_still_runs_the_parser_check(self) -> None:
        code, error, events = self.run_gate(npu=False, extra_args=["--device-id", "3"])
        self.assertEqual(code, 0, error)
        # The parser check runs, auto-detection does not.
        self.assertEqual(events, ["indices", "cuda-tests"])

    @pytest.mark.l1  # type: ignore[misc]
    def test_wheel_smoke_runs_after_tests_on_selected_device(self) -> None:
        for npu, target, gate in ((True, "npu", "pytest:npu"), (False, "cuda", "cuda-tests")):
            with self.subTest(target=target):
                code, error, events = self.run_gate(
                    npu=npu, extra_args=["--device-id", "3", "--wheel"]
                )
                self.assertEqual(code, 0, error)
                if npu:
                    self.assertEqual(events, ["native:merge:3"])
                else:
                    self.assertEqual(events[-2:], [gate, f"wheel:{target}:3:--python python3"])

    def test_empty_device_id_is_rejected(self) -> None:
        for args in (["--device-id="], ["--device-id", ""]):
            code, error, events = self.run_gate(npu=False, extra_args=args)
            self.assertNotEqual(code, 0)
            self.assertIn("requires a non-empty value", error)


if __name__ == "__main__":
    unittest.main()


pytestmark = pytest.mark.cpu_test


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
def test_ops_rec_env_tolerates_a_missing_package(tmp_path: Path) -> None:
    env = os.environ.copy()
    env.pop("OPS_REC_PKG_DIR", None)
    env.pop("PYTHONPATH", None)
    env.update(PATH=str(tmp_path) + os.pathsep + env["PATH"])
    # A stand-in interpreter that cannot locate an ops-rec package.
    (tmp_path / "python3").write_text("#!/bin/bash\nexit 1\n", newline="\n")
    (tmp_path / "python3").chmod(0o755)
    script = (ROOT / "tools/npu/ops_rec_env.sh").as_posix()
    strict = subprocess.run(
        ["bash", "-c", f'source "{script}"; load_ops_rec_env'],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert strict.returncode != 0
    assert "Cannot find env_setup.sh of an installed ops-rec package" in strict.stderr
    tolerant = subprocess.run(
        ["bash", "-c", f'source "{script}"; load_ops_rec_env --if-installed'],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert tolerant.returncode == 0, tolerant.stderr


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
def test_ops_rec_env_locates_an_installed_package(tmp_path: Path) -> None:
    site_packages = tmp_path / "site-packages"
    package_dir = site_packages / "ops_rec"
    package_dir.mkdir(parents=True)
    (package_dir / "__init__.py").write_text("", encoding="utf-8")
    (package_dir / "env_setup.sh").write_text(
        'export VLLM_GR_OPS_REC_ENV_SOURCE="$BASH_SOURCE"\n',
        encoding="utf-8",
    )
    env = os.environ.copy()
    env.pop("OPS_REC_PKG_DIR", None)
    env["PYTHONPATH"] = site_packages.as_posix()
    script = (ROOT / "tools/npu/ops_rec_env.sh").as_posix()
    result = subprocess.run(
        [
            "bash",
            "-c",
            f'source "{script}" && load_ops_rec_env && '
            'printf "%s\\n%s\\n" "$(ops_rec_package_dir)" "$VLLM_GR_OPS_REC_ENV_SOURCE"',
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    discovered, env_source = result.stdout.splitlines()
    assert Path(discovered) == package_dir
    assert Path(env_source) == package_dir / "env_setup.sh"


# Mirrors env_setup.sh of the upstream wheel: errexit stays on, an existing
# ASCEND_CUSTOM_OPP_PATH is read without a default, and every vendor directory
# and variant root is prepended unless it is already present.
UPSTREAM_ENV_SETUP = r"""set -e
_pkg_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_opp_dir="${_pkg_dir}/opp"
for _variant_dir in "${_opp_dir}"/*/; do
    if [ -d "${_variant_dir}vendors" ]; then
        for _vendor_dir in "${_variant_dir}vendors/"*/; do
            if [ -d "${_vendor_dir}" ]; then
                if [ -z "${ASCEND_CUSTOM_OPP_PATH}" ]; then
                    export ASCEND_CUSTOM_OPP_PATH="${_vendor_dir%/}"
                else
                    case ":${ASCEND_CUSTOM_OPP_PATH}:" in
                        *":${_vendor_dir%/}:"*) ;;
                        *) ASCEND_CUSTOM_OPP_PATH="${_vendor_dir%/}:${ASCEND_CUSTOM_OPP_PATH}" ;;
                    esac
                    export ASCEND_CUSTOM_OPP_PATH
                fi
            fi
        done
        _variant_root="${_variant_dir%/}"
        case ":${ASCEND_CUSTOM_OPP_PATH}:" in
            *":${_variant_root}:"*) ;;
            *) ASCEND_CUSTOM_OPP_PATH="${_variant_root}:${ASCEND_CUSTOM_OPP_PATH}" ;;
        esac
        export ASCEND_CUSTOM_OPP_PATH
    fi
done
unset _pkg_dir _opp_dir _variant_dir _vendor_dir _variant_root
"""


def run_bash(command: str, env: dict[str, str], *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", "-c", command, "bash", *args],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )


def _read_build_marker(marker: Path) -> dict[str, object]:
    """Return the provenance record and check that it carries a file digest."""
    record = json.loads(marker.read_text(encoding="utf-8"))
    digest = record.pop("payload_sha256")
    assert isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest), digest
    return record


def install_ops_rec_wheel_env(package_dir: Path) -> list[str]:
    """Create the package layout of the wheel and return its operator paths."""
    package_dir.mkdir(parents=True)
    (package_dir / "env_setup.sh").write_text(UPSTREAM_ENV_SETUP, encoding="utf-8", newline="\n")
    paths = []
    for variant in ("atlas_a2", "atlas_950"):
        root = package_dir / "opp" / variant
        (root / "vendors" / "config").mkdir(parents=True)
        paths += [root.as_posix(), (root / "vendors" / "config").as_posix()]
    return paths


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize("existing", [None, "/pre/existing/opp"])  # type: ignore[misc]
def test_ops_rec_env_loads_with_an_unset_custom_opp_path(
    tmp_path: Path, existing: str | None
) -> None:
    package_dir = tmp_path / "ops_rec"
    paths = install_ops_rec_wheel_env(package_dir)
    env = os.environ.copy()
    env.pop("OPS_REC_PKG_DIR", None)
    env.pop("ASCEND_CUSTOM_OPP_PATH", None)
    env_setup = (package_dir / "env_setup.sh").as_posix()
    helper = (ROOT / "tools/npu/ops_rec_env.sh").as_posix()
    # The wheel's own script, run without `set -u`, is the reference.
    reference = run_bash(f'source "{env_setup}" && printf "%s" "$ASCEND_CUSTOM_OPP_PATH"', env)
    assert reference.returncode == 0, reference.stderr
    assert sorted(reference.stdout.split(":")) == sorted(paths)
    strict = run_bash(f'set -u; source "{env_setup}"', env)
    assert strict.returncode != 0
    assert "ASCEND_CUSTOM_OPP_PATH: unbound variable" in strict.stderr
    if existing is not None:
        env["ASCEND_CUSTOM_OPP_PATH"] = existing
    loaded = run_bash(
        f'set -u; source "{helper}" && OPS_REC_PKG_DIR="{package_dir}" load_ops_rec_env '
        '&& printf "%s\\n%s\\n" "$-" "$ASCEND_CUSTOM_OPP_PATH"',
        env,
    )
    assert loaded.returncode == 0, loaded.stderr
    flags, custom_opp = loaded.stdout.splitlines()
    assert "e" not in flags
    assert custom_opp == reference.stdout + (f":{existing}" if existing else "")


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "existing", ["", "/pre/existing/opp", "one-entry", "complete"]
)
def test_ops_rec_profile_snippet_only_exports_the_custom_opp_path(
    tmp_path: Path, existing: str
) -> None:
    package_dir = tmp_path / "ops_rec"
    paths = install_ops_rec_wheel_env(package_dir)
    env = os.environ.copy()
    env.pop("OPS_REC_PKG_DIR", None)
    env.pop("ASCEND_CUSTOM_OPP_PATH", None)
    helper = (ROOT / "tools/npu/ops_rec_env.sh").as_posix()
    snippet = tmp_path / "ops-rec-env.sh"
    generated = run_bash(
        f'source "{helper}" && OPS_REC_PKG_DIR="{package_dir}" ops_rec_profile_snippet '
        f'> "{snippet}"',
        env,
    )
    assert generated.returncode == 0, generated.stderr
    text = snippet.read_text(encoding="utf-8")
    # Login shells keep their options: the snippet only assigns variables.
    assert not re.search(r"^\s*(set|source|cd|\.)\s", text, re.MULTILINE)
    env_setup = (package_dir / "env_setup.sh").as_posix()
    reference = run_bash(f'source "{env_setup}" && printf "%s" "$ASCEND_CUSTOM_OPP_PATH"', env)
    assert reference.returncode == 0, reference.stderr
    preexisting = {
        "": "",
        "/pre/existing/opp": "/pre/existing/opp",
        "one-entry": reference.stdout.split(":")[0],
        "complete": reference.stdout,
    }[existing]
    if preexisting:
        env["ASCEND_CUSTOM_OPP_PATH"] = preexisting
    snippet_path = snippet.as_posix()
    for mode in ("set +e", "set -e", "set -eu"):
        loaded = run_bash(
            f'{mode}; source "{snippet_path}" || exit 7\n'
            'first="$ASCEND_CUSTOM_OPP_PATH"\n'
            f'source "{snippet_path}" || exit 7\n'
            '[[ "$first" == "$ASCEND_CUSTOM_OPP_PATH" ]] || exit 8\n'
            'printf "%s\\n%s\\n" "$-" "$ASCEND_CUSTOM_OPP_PATH"\n'
            "false\n"
            "echo unreachable",
            env,
        )
        lines = loaded.stdout.splitlines()
        if mode == "set +e":
            # Errexit stays off, so the trailing ``false`` does not stop the shell.
            assert "unreachable" in lines
            assert loaded.returncode == 0, loaded.stderr
        else:
            assert "unreachable" not in lines
            assert loaded.returncode != 0
        flags, custom_opp = lines[:2]
        assert ("e" in flags) == (mode != "set +e")
        if preexisting in ("", "/pre/existing/opp"):
            assert custom_opp == reference.stdout + (f":{preexisting}" if preexisting else "")
        else:
            assert sorted(custom_opp.split(":")) == sorted(paths)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
def test_ops_rec_build_marker_matches_revision_and_variants(tmp_path: Path) -> None:
    helper = (ROOT / "tools/npu/ops_rec_env.sh").as_posix()
    package_dir = tmp_path / "ops_rec"
    package_dir.mkdir()
    marker = package_dir / ".vllm-gr-build.json"
    env = os.environ.copy()
    revision, other = "a" * 40, "b" * 40
    matches = f'source "{helper}"; ops_rec_stamp_matches "$@"'
    build = f'source "{helper}"; ops_rec_stamp_build "$@"'

    def covers(*socs: str) -> bool:
        return run_bash(matches, env, package_dir.as_posix(), revision, *socs).returncode == 0

    def stamp(*socs: str) -> None:
        built = run_bash(build, env, package_dir.as_posix(), revision, *socs)
        assert built.returncode == 0, built.stderr

    assert not covers()
    stamp()
    assert _read_build_marker(marker) == {
        "source_revision": revision,
        "socs": None,
        "ops": "all",
    }
    # Without a variant list the wheel was built for every variant.
    assert covers()
    assert covers("atlas_a2")
    assert covers("atlas_950")
    assert run_bash(matches, env, package_dir.as_posix(), other).returncode == 1
    stamp("atlas_a2")
    assert json.loads(marker.read_text(encoding="utf-8"))["socs"] == "atlas_a2"
    # A wheel built for one chip does not vouch for another one, for a wider
    # request or for an unknown host, which needs every variant.
    assert covers("atlas_a2")
    assert not covers("atlas_950")
    assert not covers("atlas_a2,atlas_950")
    assert not covers()
    stamp("atlas_a2,atlas_950")
    assert covers("atlas_950")
    assert covers("atlas_a2")

    # pip removes only the files that a wheel's RECORD lists, so a reinstall
    # of another wheel at the same version keeps the marker. The marker
    # vouches for the files beside it only while its digest can be reproduced.
    stamp()
    adapter = package_dir / "ops_rec_atlas_a2.so"
    adapter.write_bytes(b"adapter")
    assert run_bash(matches, env, package_dir.as_posix(), revision).returncode == 2
    stamp()
    assert covers()
    adapter.write_bytes(b"replaced adapter")
    assert run_bash(matches, env, package_dir.as_posix(), revision).returncode == 2
    # Another revision is reported before the digest, and a marker written
    # before digests were recorded cannot vouch for the installed files.
    assert run_bash(matches, env, package_dir.as_posix(), other).returncode == 1
    stamp()
    record = json.loads(marker.read_text(encoding="utf-8"))
    del record["payload_sha256"]
    marker.write_text(json.dumps(record), encoding="utf-8")
    assert run_bash(matches, env, package_dir.as_posix(), revision).returncode == 2

    # Bytecode and the marker itself are not part of the wheel.
    stamp()
    (package_dir / "__pycache__").mkdir()
    (package_dir / "__pycache__" / "env_setup.cpython-311.pyc").write_bytes(b"bytecode")
    (package_dir / ".vllm-gr-build.json.tmp").write_text("partial", encoding="utf-8")
    assert covers()
    (package_dir / ".vllm-gr-build.json.tmp").unlink()

    # A single module is hashed on its own: the modules installed next to it
    # belong to other distributions.
    site_dir = tmp_path / "site"
    site_dir.mkdir()
    (site_dir / "ops_rec.py").write_text("VALUE = 1\n", encoding="utf-8", newline="\n")
    site_marker = site_dir / ".vllm-gr-build.json"
    assert run_bash(build, env, site_dir.as_posix(), revision).returncode == 0
    (site_dir / "torch.py").write_text("VALUE = 2\n", encoding="utf-8", newline="\n")
    assert run_bash(matches, env, site_dir.as_posix(), revision).returncode == 0
    (site_dir / "ops_rec.py").write_text("VALUE = 3\n", encoding="utf-8", newline="\n")
    assert run_bash(matches, env, site_dir.as_posix(), revision).returncode == 2
    assert _read_build_marker(site_marker)["socs"] is None

    marker.write_text("{", encoding="utf-8")
    assert run_bash(matches, env, package_dir.as_posix(), revision).returncode != 0
    assert list(package_dir.glob("*.tmp")) == []


def _write_fake_ops_rec_runtime(tmp_path: Path) -> dict[str, list[str]]:
    # Simulate torch and the operator package offline. ``torch.ops.ops_rec.<name>``
    # resolves only for registered operators; each variant registers its own.
    (tmp_path / "torch.py").write_text(
        "REGISTERED = set()\n"
        "class _Ops:\n"
        "    def __getattr__(self, name):\n"
        "        return _Namespace()\n"
        "class _Namespace:\n"
        "    def __getattr__(self, name):\n"
        "        if name not in REGISTERED:\n"
        "            raise AttributeError(name)\n"
        "        return lambda *args: None\n"
        "ops = _Ops()\n",
        newline="\n",
    )
    fused = ['"cache_unshared_kv"', '"select_unshared_kv"', '"x_attention"', '"beam_search_group"']
    variants = {
        "ready": fused + ['"onerec_final_beam_select"', '"rec_constrained_top_k"'],
        "legacy-names": fused + ['"beam_search_rec_final_select"', '"rec_constrained_topk"'],
        "missing-topk": fused + ['"onerec_final_beam_select"'],
        "missing-op": ['"cache_unshared_kv"'],
    }
    for name, registered in variants.items():
        (tmp_path / f"{name}.py").write_text(
            "import torch\n"
            f"torch.REGISTERED.update({{{', '.join(registered)}}})\n"
            f"open('{name}', 'w').close()\n",
            newline="\n",
        )
    return variants


def _ops_rec_installer_env(tmp_path: Path) -> dict[str, str]:
    # No setting of the host that runs the test may reach the installer, and
    # its ``python3`` is this interpreter without site packages.
    env = os.environ.copy()
    for name in (
        "ASCEND_TOOLKIT_HOME",
        "ASCEND_HOME_PATH",
        "ASCEND_TOOLKIT_ENV",
        "OPS_REC_REVISION",
        "OPS_REC_PKG_DIR",
        "OPS_REC_DIR",
        "OPS_REC_REPOSITORY",
        "SOC_VERSION",
        "OPS_REC_SOCS",
    ):
        env.pop(name, None)
    interpreter = tmp_path / "python3"
    interpreter.write_text('#!/bin/bash\nexec "$TEST_PYTHON" -S "$@"\n', newline="\n")
    interpreter.chmod(0o755)
    env.update(
        PATH=str(tmp_path) + os.pathsep + env["PATH"],
        TEST_PYTHON=Path(sys.executable).as_posix(),
        PYTHONPATH=str(tmp_path),
        OPS_REC_SKIP_NPU_CHECK="1",
    )
    return env


def _write_ops_rec_default_build(tmp_path: Path) -> Path:
    # Fake the built-in build path: a source checkout whose build.sh zips
    # ``ready.py`` into a wheel, a toolkit environment, and a pip that records
    # its arguments and applies what a real run changes.
    checkout = tmp_path / "upstream"
    subprocess.run(["git", "init", "-q", str(checkout)], check=True)
    # Exercise the wheel build instructions without a device or network:
    # build.sh only produces the wheel, and the installer installs it.
    (checkout / "build.sh").write_text(
        "[[ -n ${ASCEND_HOME_PATH:-} ]] || exit 1\n"
        'socs=""; [[ $1 == --socs ]] && { socs=$2; shift 2; }\n'
        '[[ $# -eq 0 && $socs == "$EXPECTED_SOCS" ]] || exit 1\n'
        'touch "$TEST_ROOT/built"; rm -rf dist; mkdir -p dist\n'
        "if [[ ${BUILD_WHEEL:-1} == 1 ]]; then\n"
        '    cp "$TEST_ROOT/ready.py" ops_rec.py\n'
        '    "$TEST_PYTHON" -m zipfile -c dist/ops_rec-0.0.0-py3-none-manylinux_2_39_aarch64.whl ops_rec.py\n'
        "fi\n",
        newline="\n",
    )
    commit = [
        "git",
        "-C",
        str(checkout),
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.com",
    ]
    subprocess.run([*commit, "add", "build.sh"], check=True)
    subprocess.run([*commit, "commit", "-qm", "test"], check=True)
    toolkit_env = tmp_path / "toolkit/set_env.sh"
    toolkit_env.parent.mkdir(parents=True)
    toolkit_env.write_text('export ASCEND_HOME_PATH="$TEST_ROOT/toolkit"\n', newline="\n")
    fake_pip = tmp_path / "pip"
    fake_pip.mkdir()
    (fake_pip / "__init__.py").write_text("", newline="\n")
    (fake_pip / "__main__.py").write_text(
        "import os\n"
        "import sys\n"
        "import zipfile\n"
        "from pathlib import Path\n"
        "\n"
        "args = sys.argv[1:]\n"
        "root = Path(os.environ['TEST_ROOT'])\n"
        "if args[0] == 'uninstall':\n"
        "    if os.environ.get('PIP_UNINSTALL_FAILS'):\n"
        "        sys.exit(1)\n"
        "    (root / 'ops_rec.py').unlink(missing_ok=True)\n"
        "    raise SystemExit(0)\n"
        "assert args[0] == 'install', args\n"
        "(root / 'pip-install.txt').write_text('\\n'.join(args), encoding='utf-8')\n"
        "if os.environ.get('PIP_REFUSES'):\n"
        "    sys.exit(1)\n"
        "with zipfile.ZipFile(args[-1]) as wheel:\n"
        "    wheel.extract('ops_rec.py', root)\n",
        newline="\n",
    )
    return checkout


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("initial", "after_build", "built", "ok", "soc"),
    [
        # Only a marker for the pinned revision whose wheel covers the chip
        # this run builds for reuses the installed wheel.
        ("stamped", "fail", False, True, "a2"),
        ("stamped-all", "fail", False, True, ""),
        ("stamped-all", "fail", False, True, "950"),
        ("stamped", "rebuild", True, True, "a2"),
        ("stamped-legacy", "fail", False, True, "a2"),
        # Registered operators alone do not prove the source of the wheel.
        ("ready", "ready", True, True, ""),
        ("ready", "fail", True, False, ""),
        ("stamped-stale", "ready", True, True, "a2"),
        # A wheel built from the pinned revision for another chip, or for one
        # chip on a host whose chip is unknown, is rebuilt.
        ("stamped", "fail", True, False, ""),
        ("stamped", "fail", True, False, "950"),
        ("stamped", "ready", True, True, "950"),
        # pip reinstalled other files at the same version after the marker was
        # written; they register the same operators and are still not the
        # wheel the marker vouches for. The run pins no revision, so only the
        # digest can tell that the wheel must be rebuilt.
        ("stamped-replaced", "ready", True, True, "a2"),
        ("missing", "ready", True, True, ""),
        ("missing-op", "ready", True, True, ""),
        ("missing-topk", "ready", True, True, ""),
        ("missing", "missing-topk", True, False, ""),
        ("broken", "broken", True, False, ""),
        ("missing", "fail", True, False, ""),
        ("missing", "default-a2", True, True, "a2"),
        ("missing", "default-acl-950", True, True, "950"),
        ("missing", "default-all", True, True, ""),
        # The installer installs the built wheel itself and needs exactly one.
        ("missing", "default-no-wheel", True, False, ""),
        ("missing", "default-pip-refuses", True, False, ""),
        # A build that ends before the wheel is replaced keeps the marker of
        # the installed wheel.
        ("stamped", "default-no-wheel", True, False, "950"),
        # A refused uninstall leaves the previous package in place unstamped.
        ("ready", "default-uninstall-refuses", True, False, ""),
        ("stamped", "wrong-pin", False, False, ""),
        ("ready", "custom-pin", False, False, ""),
    ],
)
def test_install_ops_rec_checks_registered_ops(
    tmp_path: Path, initial: str, after_build: str, built: bool, ok: bool, soc: str
) -> None:
    variants = _write_fake_ops_rec_runtime(tmp_path)
    env = _ops_rec_installer_env(tmp_path)
    package = tmp_path / "ops_rec.py"
    for name, registered in variants.items():
        (tmp_path / f"{name}.py").write_text(
            "import torch\n"
            f"torch.REGISTERED.update({{{', '.join(registered)}}})\n"
            f"open('{name}', 'w').close()\n",
            newline="\n",
        )
    if initial in variants:
        package.write_text((tmp_path / f"{initial}.py").read_text(), newline="\n")
    elif initial == "broken":
        package.write_text("raise ImportError('unresolved library')\n", newline="\n")
    elif initial.startswith("stamped"):
        # An earlier built-in build left its provenance marker in the package.
        variant = "legacy-names" if initial == "stamped-legacy" else "ready"
        package.write_text((tmp_path / f"{variant}.py").read_text(), newline="\n")
        pin = re.search(
            r'OPS_REC_PIN="\$\{OPS_REC_REVISION:-([0-9a-f]{40})\}"',
            (ROOT / "tools/npu/install_ops_rec.sh").read_text(encoding="utf-8"),
        )
        assert pin is not None, "install_ops_rec.sh must pin a full ops-rec revision"
        stamped_revision = "f" * 40 if initial == "stamped-stale" else pin.group(1)
        # "stamped-all" records a wheel built for every variant.
        stamped = run_bash(
            f'source "{ROOT / "tools/npu/ops_rec_env.sh"}"; ops_rec_stamp_build "$@"',
            env,
            tmp_path.as_posix(),
            stamped_revision,
            "" if initial == "stamped-all" else "atlas_a2",
        )
        assert stamped.returncode == 0, stamped.stderr
        if initial == "stamped-replaced":
            package.write_text(
                package.read_text(encoding="utf-8") + "# reinstalled by pip at the same version\n",
                encoding="utf-8",
                newline="\n",
            )
    if soc == "950":
        # The installer falls back to acl.get_soc_name() without SOC_VERSION.
        (tmp_path / "acl.py").write_text(
            'def get_soc_name():\n    return "Ascend950DT_9572"\n', newline="\n"
        )
    build = tmp_path / "build.sh"
    build.write_text(
        'touch built\ncase "$BUILD_RESULT" in\n'
        "  ready) cp ready.py ops_rec.py ;;\n"
        "  missing-topk) cp missing-topk.py ops_rec.py ;;\n"
        "  fail) exit 7 ;;\nesac\n",
        newline="\n",
    )
    env.update(
        OPS_REC_BUILD_SCRIPT=build.as_posix(),
        BUILD_RESULT=after_build,
        OPS_REC_FORCE_REBUILD="1" if after_build == "rebuild" else "0",
    )
    # The chip this run detects decides the variant that is built.
    expected_socs = {"a2": "atlas_a2", "950": "atlas_950"}.get(soc, "")
    if soc == "a2":
        env["SOC_VERSION"] = "Ascend910B1"
    if after_build in (
        "default-a2",
        "default-acl-950",
        "default-all",
        "default-no-wheel",
        "default-pip-refuses",
        "default-uninstall-refuses",
        "wrong-pin",
        "custom-pin",
    ):
        checkout = _write_ops_rec_default_build(tmp_path)
        toolkit_env = tmp_path / "toolkit/set_env.sh"
        if after_build != "custom-pin":
            env.pop("OPS_REC_BUILD_SCRIPT")
        env.update(
            OPS_REC_DIR=checkout.as_posix(),
            ASCEND_TOOLKIT_ENV=toolkit_env.as_posix(),
            TEST_ROOT=tmp_path.as_posix(),
            EXPECTED_SOCS=expected_socs,
        )
        if after_build == "default-no-wheel":
            env["BUILD_WHEEL"] = "0"
        if after_build == "default-pip-refuses":
            env["PIP_REFUSES"] = "1"
        if after_build == "default-uninstall-refuses":
            env["PIP_UNINSTALL_FAILS"] = "1"
        if after_build.startswith("default-"):
            env["OPS_REC_REVISION"] = subprocess.check_output(
                ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
            ).strip()
    if after_build in ("wrong-pin", "custom-pin"):
        env["OPS_REC_REVISION"] = "unavailable-test-revision"
    result = subprocess.run(
        ["bash", (ROOT / "tools/npu/install_ops_rec.sh").as_posix()],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert (result.returncode == 0) == ok, result.stderr
    assert (tmp_path / "built").exists() == built
    marker = tmp_path / ".vllm-gr-build.json"
    if ok and not built:
        # The early exit keeps the marker that vouched for the installed wheel.
        assert "already installed" in result.stdout
        record = _read_build_marker(marker)
        assert record["source_revision"] == stamped_revision
    elif after_build == "default-no-wheel" and initial.startswith("stamped"):
        # The build for another chip ended before the installed wheel was
        # replaced, so the marker that vouches for that wheel stays as it was.
        assert _read_build_marker(marker) == {
            "source_revision": stamped_revision,
            "socs": "atlas_a2",
            "ops": "all",
        }
        assert "expected exactly one ops_rec wheel" in result.stderr
    elif initial == "stamped" and soc == "950":
        # The pinned revision is rebuilt when the wheel lacks this run's chip.
        assert "for atlas_950; rebuilding it" in result.stdout
    elif after_build in (
        "default-no-wheel",
        "default-pip-refuses",
        "default-uninstall-refuses",
    ):
        # A build without a wheel or a refused pip step stops before stamping.
        assert not marker.exists()
        expected_error = {
            "default-no-wheel": "expected exactly one ops_rec wheel",
            "default-pip-refuses": "could not install",
            "default-uninstall-refuses": "could not remove the installed ops_rec package",
        }[after_build]
        assert expected_error in result.stderr
    elif after_build == "wrong-pin":
        # The checkout cannot serve this run, so the installed wheel keeps the
        # marker that vouches for it.
        record = _read_build_marker(marker)
        assert record["source_revision"] == stamped_revision
    elif after_build.startswith("default-"):
        assert _read_build_marker(marker) == {
            "source_revision": env["OPS_REC_REVISION"],
            "socs": expected_socs or None,
            "ops": "all",
        }
        # The installer passes the wheel's own platform tag instead of letting
        # pip compare it with the host glibc, and targets the directory pip
        # itself would choose for the package.
        recorded = (tmp_path / "pip-install.txt").read_text(encoding="utf-8").split("\n")
        assert recorded[:7] == [
            "install",
            "--force-reinstall",
            "--no-deps",
            "--only-binary=:all:",
            "--platform",
            "manylinux_2_39_aarch64",
            "--target",
        ]
        # Resolve the expectation with the installer's isolated interpreter:
        # python -S in a venv reports the base installation's paths.
        target_paths = subprocess.check_output(
            [
                (tmp_path / "python3").as_posix(),
                "-c",
                "import site, sysconfig; "
                "print(sysconfig.get_path('platlib')); "
                "print(site.getusersitepackages())",
            ],
            env=env,
            text=True,
            timeout=20,
        ).splitlines()
        assert recorded[7] in target_paths
        assert recorded[8:] == [
            f"{checkout.as_posix()}/dist/ops_rec-0.0.0-py3-none-manylinux_2_39_aarch64.whl"
        ]
    else:
        # A custom build script replaces the wheel by its own means and leaves
        # no marker behind, whether it succeeds or fails.
        assert not marker.exists(), marker.read_text(encoding="utf-8") if marker.exists() else ""
    if initial == "stamped-replaced":
        assert "differs from the wheel its build marker" in result.stdout
        assert "already installed" not in result.stdout
    if after_build == "missing-topk":
        assert "missing registered operators: rec_constrained_topk" in result.stderr
    if after_build == "wrong-pin":
        assert "is missing from this checkout" in result.stderr
    if after_build == "custom-pin":
        assert "OPS_REC_REVISION requires the built-in build path" in result.stderr
    if after_build == "default-all":
        assert "Could not determine SOC" in result.stdout


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
def test_install_ops_rec_builds_each_default_pin_in_its_own_checkout(tmp_path: Path) -> None:
    # The default checkout lives under the installer's own repository, so the
    # scripts run from a copy of the workspace.
    site_dir = tmp_path / "site"
    site_dir.mkdir()
    scripts = tmp_path / "workspace/tools/npu"
    scripts.mkdir(parents=True)
    for name in ("install_ops_rec.sh", "ops_rec_env.sh"):
        shutil.copy(ROOT / "tools/npu" / name, scripts / name)
    _write_fake_ops_rec_runtime(site_dir)
    checkout = _write_ops_rec_default_build(site_dir)
    commit = [
        "git",
        "-C",
        str(checkout),
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.com",
    ]
    subprocess.run([*commit, "commit", "-qm", "second", "--allow-empty"], check=True)
    pins = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-list", "HEAD"], text=True
    ).split()
    env = _ops_rec_installer_env(site_dir)
    env.update(
        OPS_REC_REPOSITORY=checkout.as_posix(),
        ASCEND_TOOLKIT_ENV=(site_dir / "toolkit/set_env.sh").as_posix(),
        TEST_ROOT=site_dir.as_posix(),
        EXPECTED_SOCS="",
    )
    marker = site_dir / ".vllm-gr-build.json"
    third_party = tmp_path / "workspace/third_party"
    for pin in reversed(pins):
        # Each pin is installed into the workspace the previous one used.
        env["OPS_REC_REVISION"] = pin
        result = subprocess.run(
            ["bash", (scripts / "install_ops_rec.sh").as_posix()],
            cwd=scripts.parent.parent,
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert _read_build_marker(marker) == {
            "source_revision": pin,
            "socs": None,
            "ops": "all",
        }
    assert sorted(path.name for path in third_party.iterdir()) == sorted(
        f"ops-rec-{pin[:12]}" for pin in pins
    )
    for pin in pins:
        installed = third_party / f"ops-rec-{pin[:12]}"
        assert (
            subprocess.check_output(
                ["git", "-C", str(installed), "rev-parse", "HEAD"], text=True
            ).strip()
            == pin
        )


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
def test_install_ops_rec_keeps_stamp_when_default_build_fails(tmp_path: Path) -> None:
    # The marker of an installed wheel is removed only when the wheel is about
    # to be replaced, so a later build that fails leaves the wheel reusable.
    # The installer reuses a wheel only for the revision it pins by default, so
    # the scripts run from a copy whose pin names the commit of the test
    # checkout, which lives under the workspace like a real clone.
    site_dir = tmp_path / "site"
    site_dir.mkdir()
    scripts = tmp_path / "workspace/tools/npu"
    scripts.mkdir(parents=True)
    for name in ("install_ops_rec.sh", "ops_rec_env.sh"):
        shutil.copy(ROOT / "tools/npu" / name, scripts / name)
    _write_fake_ops_rec_runtime(site_dir)
    checkout = _write_ops_rec_default_build(site_dir)
    pin = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    installer = scripts / "install_ops_rec.sh"
    installer.write_text(
        re.sub(
            r'OPS_REC_PIN="\$\{OPS_REC_REVISION:-[0-9a-f]{40}\}"',
            f'OPS_REC_PIN="${{OPS_REC_REVISION:-{pin}}}"',
            installer.read_text(encoding="utf-8"),
        ),
        encoding="utf-8",
        newline="\n",
    )
    env = _ops_rec_installer_env(site_dir)
    env.update(
        OPS_REC_REPOSITORY=checkout.as_posix(),
        ASCEND_TOOLKIT_ENV=(site_dir / "toolkit/set_env.sh").as_posix(),
        TEST_ROOT=site_dir.as_posix(),
    )
    marker = site_dir / ".vllm-gr-build.json"
    built = site_dir / "built"
    chips = {"a2": ("Ascend910B1", "atlas_a2"), "950": ("Ascend950DT_9572", "atlas_950")}

    def install(chip: str) -> subprocess.CompletedProcess[str]:
        env["SOC_VERSION"], env["EXPECTED_SOCS"] = chips[chip]
        return subprocess.run(
            ["bash", installer.as_posix()],
            cwd=scripts.parent.parent,
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )

    first = install("a2")
    assert first.returncode == 0, first.stderr
    stamped = marker.read_bytes()
    assert _read_build_marker(marker)["socs"] == "atlas_a2"
    built.unlink()
    # The build for the other chip produces no wheel.
    env["BUILD_WHEEL"] = "0"
    failed = install("950")
    assert failed.returncode != 0
    assert "expected exactly one ops_rec wheel" in failed.stderr
    assert "for atlas_950; rebuilding it" in failed.stdout
    assert marker.read_bytes() == stamped
    # The installed wheel still serves the chip it was built for.
    built.unlink()
    env["BUILD_WHEEL"] = "1"
    again = install("a2")
    assert again.returncode == 0, again.stderr
    assert "already installed" in again.stdout
    assert not built.exists()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.skipif(shutil.which("bash") is None, reason="Bash required")  # type: ignore[misc]
def test_install_ops_rec_rejects_unready_npu_environment(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("bash", "dirname"):
        source = shutil.which(name)
        assert source is not None
        (bin_dir / name).symlink_to(source)
    fake_python = bin_dir / "python3"
    fake_python.write_text("#!/bin/bash\nexit 1\n", newline="\n")
    fake_python.chmod(0o755)
    env = os.environ.copy()
    for name in (
        "OPS_REC_SKIP_NPU_CHECK",
        "OPS_REC_FORCE_REBUILD",
        "OPS_REC_REVISION",
        "OPS_REC_PKG_DIR",
    ):
        env.pop(name, None)
    env["PATH"] = bin_dir.as_posix()
    env["ASCEND_HOME_PATH"] = (tmp_path / "toolkit").as_posix()
    result = subprocess.run(
        ["bash", (ROOT / "tools/npu/install_ops_rec.sh").as_posix()],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode != 0
    assert "NPU environment is not ready" in result.stderr
