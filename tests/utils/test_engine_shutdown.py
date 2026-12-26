# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import builtins
import os
import signal
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest

from vllm_gr.entrypoints.common.lifecycle import shutdown_sync_engine


@pytest.mark.parametrize(  # type: ignore[misc]
    "configured,override,expected",
    [
        (0, None, None),
        (0, "0", None),
        (0, "23", None),
        (1, "23", 1),
        (10, None, 10),
        (30, None, 30),
    ],
)
def test_sync_core_shutdown_receives_configured_drain_budget(
    monkeypatch: pytest.MonkeyPatch, configured: int, override: str | None, expected: int | None
) -> None:
    from tests.helpers.cuda_platform import CudaGRPlatform

    key = "VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS"
    if override is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, override)
    core = SimpleNamespace(shutdown=Mock())
    engine = SimpleNamespace(
        engine_core=core, vllm_config=SimpleNamespace(shutdown_timeout=configured)
    )

    shutdown_sync_engine(engine, worker_timeout=CudaGRPlatform().worker_shutdown_timeout)

    core.shutdown.assert_called_once_with(timeout=expected)


@pytest.mark.parametrize(  # type: ignore[misc]
    "drain,override,expected",
    [
        (0, None, 15),
        (0, "", 15),
        (0, "-1", None),
        (0, "bad", None),
        (0, "0", 0),
        (0, "23", 23),
        (3, "23", 3),
    ],
)
def test_ascend_engine_cleanup_window(
    monkeypatch: pytest.MonkeyPatch, drain: int, override: str | None, expected: int | None
) -> None:
    from vllm.v1.engine.utils import get_engine_process_shutdown_timeout

    from vllm_gr.platforms.npu.backend.runtime import runtime, spawn_patch
    from vllm_gr.platforms.npu.gr.platform import AscendGRPlatform

    monkeypatch.setattr(runtime, "install_npu_allocator_compat", lambda: False)
    monkeypatch.setattr(spawn_patch, "apply_npu_spawn_patch", lambda: False)
    key = "VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS"
    monkeypatch.setenv(key, override or "")
    if override is None:
        monkeypatch.delenv(key)
    platform = AscendGRPlatform()
    if expected is None:
        with pytest.raises(ValueError, match=key):
            platform.prepare_gr_engine()
        return
    platform.prepare_gr_engine()
    # The async API server passes the configured request timeout explicitly.
    assert get_engine_process_shutdown_timeout(drain, drain) == expected
    core = SimpleNamespace(shutdown=Mock())
    # The sync entrypoint should not need device metadata to honor the window.
    config = SimpleNamespace(shutdown_timeout=drain)
    shutdown_sync_engine(
        SimpleNamespace(engine_core=core, vllm_config=config),
        worker_timeout=platform.worker_shutdown_timeout,
    )
    core.shutdown.assert_called_once_with(timeout=expected)


def test_sync_core_without_config_keeps_default_cleanup_window() -> None:
    core = SimpleNamespace(shutdown=Mock())

    shutdown_sync_engine(SimpleNamespace(engine_core=core))

    core.shutdown.assert_called_once_with(timeout=None)


def test_engine_owned_shutdown_keeps_its_protocol() -> None:
    engine = SimpleNamespace(
        shutdown=Mock(),
        engine_core=SimpleNamespace(shutdown=Mock()),
        vllm_config=SimpleNamespace(shutdown_timeout=10),
    )

    shutdown_sync_engine(engine)

    engine.shutdown.assert_called_once_with()
    engine.engine_core.shutdown.assert_not_called()


def test_shutdown_error_is_not_retried_without_the_budget() -> None:
    shutdown = Mock(side_effect=RuntimeError("shutdown failed"))
    engine = SimpleNamespace(
        engine_core=SimpleNamespace(shutdown=shutdown),
        vllm_config=SimpleNamespace(shutdown_timeout=10),
    )

    with pytest.raises(RuntimeError, match="shutdown failed"):
        shutdown_sync_engine(engine)

    shutdown.assert_called_once_with(timeout=10)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "stage", ["compile", "config_error", "import_error", "warmup", "unload"]
)
def test_compiler_preserves_shutdown_handlers(monkeypatch: pytest.MonkeyPatch, stage: str) -> None:
    from torch.fx import symbolic_trace
    from vllm.config import CompilationMode

    from vllm_gr.platforms.npu.backend.compilation import compiler as compilation
    from vllm_gr.platforms.npu.backend.graph.manager import AscendGraphManager

    original = {signal.SIGTERM: Mock(), signal.SIGINT: Mock()}
    active = original.copy()
    handler = Mock()
    signals = SimpleNamespace(
        SIGTERM=signal.SIGTERM,
        SIGINT=signal.SIGINT,
        getsignal=active.get,
        signal=active.__setitem__,
    )
    monkeypatch.setattr(compilation, "signal", signals)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    real_import = builtins.__import__

    def take_over() -> None:
        # Only the real torch-npu module owns the handler, not its lazy proxy.
        monkeypatch.setitem(
            sys.modules, "torch_npu.dynamo.npugraph_ex", SimpleNamespace(_signal_handler=handler)
        )
        active.update(dict.fromkeys(original, handler))

    def configure() -> SimpleNamespace:
        if stage == "config_error":
            take_over()
            raise RuntimeError("compiler setup failed")
        return SimpleNamespace()

    def check_restored(*args: object, **kwargs: object) -> Mock:
        assert active == original
        return Mock()

    static = SimpleNamespace(
        _use_process_isolation=True,
        compile_static_kernel=Mock(side_effect=check_restored),
        uninstall_static_kernel=Mock(side_effect=check_restored),
    )
    vendor = SimpleNamespace(CompilerConfig=configure, get_npu_backend=check_restored)
    imported = []

    def load(name: str, *args: Any, **kwargs: Any) -> Any:
        if name != "npugraph_ex" and not name.startswith("npugraph_ex._acl_concrete_graph"):
            return real_import(name, *args, **kwargs)
        imported.append(name)
        if stage != "config_error":
            take_over()
        if stage == "import_error":
            raise ImportError("compiler import failed")
        if name.endswith(".static_kernel"):
            return static
        return vendor if name == "npugraph_ex" else SimpleNamespace(static_kernel=static)

    compiler = compilation.AscendCompiler()
    graph = symbolic_trace(lambda x: (x,))
    config = SimpleNamespace(compilation_config=SimpleNamespace(mode=CompilationMode.NONE))
    manager = SimpleNamespace(
        options={"enable_static_kernel": True},
        runner=SimpleNamespace(vllm_config=config),
        _static_kernel_initialized=True,
        decode={},
        prefill={},
        piecewise=None,
    )
    with patch("builtins.__import__", load):
        if stage == "warmup":
            AscendGraphManager._warm_capture(manager, Mock())
            static.compile_static_kernel.assert_called_once()
        elif stage == "unload":
            AscendGraphManager._reset_graphs(manager)
            static.uninstall_static_kernel.assert_called_once()
        elif stage == "config_error":
            with pytest.raises(RuntimeError, match="compiler setup failed"):
                compiler.compile(graph, [], {}, None)
        elif stage == "import_error":
            with pytest.raises(ImportError, match="compiler import failed"):
                compiler.compile(graph, [], {}, None)
        else:
            compiler.compile(graph, [], {}, None)
    assert len(imported) == 1
    assert active == original
    handler.assert_not_called()


def _deliver_signal_during_setup() -> None:
    from vllm_gr.platforms.npu.backend.compilation import compiler as compilation

    received: list[tuple[str, int]] = []

    def caller(signum: int, frame: object) -> None:
        received.append(("caller", signum))

    def vendor(signum: int, frame: object) -> None:
        received.append(("vendor", signum))
        signal.signal(signum, signal.SIG_IGN)

    module = ModuleType("torch_npu.dynamo.npugraph_ex")
    vars(module)["_signal_handler"] = vendor
    sys.modules[module.__name__] = module
    signal.signal(signal.SIGINT, caller)
    signal.signal(signal.SIGTERM, caller)
    with compilation._preserve_shutdown_handlers():
        signal.signal(signal.SIGINT, vendor)
        signal.signal(signal.SIGTERM, vendor)
        signal.raise_signal(signal.SIGINT)
    # An already consumed signal cannot be replayed. Restore the other one independently.
    assert signal.getsignal(signal.SIGINT) == signal.SIG_IGN
    assert signal.getsignal(signal.SIGTERM) is caller
    signal.raise_signal(signal.SIGTERM)
    assert received == [("vendor", signal.SIGINT), ("caller", signal.SIGTERM)]


@pytest.mark.l1  # type: ignore[misc]
def test_signal_during_compiler_setup_is_not_replayed() -> None:
    # Keep real signal delivery and disposition changes out of the pytest process.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from tests.utils.test_engine_shutdown import _deliver_signal_during_setup; "
            "_deliver_signal_during_setup()",
        ],
        check=True,
        timeout=90,
    )


@pytest.mark.l1  # type: ignore[misc]
def test_compiler_leaves_unrelated_and_ignored_handlers(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.platforms.npu.backend.compilation import compiler as compilation

    vendor = Mock()
    other = Mock()
    active: dict[signal.Signals, object] = {signal.SIGINT: Mock(), signal.SIGTERM: Mock()}
    install = Mock()
    monkeypatch.setitem(
        sys.modules, "torch_npu.dynamo.npugraph_ex", SimpleNamespace(_signal_handler=vendor)
    )
    signals = SimpleNamespace(
        SIGTERM=signal.SIGTERM, SIGINT=signal.SIGINT, getsignal=active.get, signal=install
    )
    monkeypatch.setattr(compilation, "signal", signals)
    with compilation._preserve_shutdown_handlers():
        active[signal.SIGINT] = other
        active[signal.SIGTERM] = signal.SIG_IGN
    install.assert_not_called()


@pytest.mark.l1  # type: ignore[misc]
def test_compiler_skips_signals_on_background_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from vllm_gr.platforms.npu.backend.compilation import compiler as compilation

    def compile_in_thread() -> None:
        with compilation._preserve_shutdown_handlers():
            pass

    monkeypatch.setattr(compilation, "signal", None)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(compile_in_thread).result()


@pytest.mark.l1  # type: ignore[misc]
def test_shutdown_budget_follows_the_selected_npu_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.platforms.interface import GRPlatform
    from vllm_gr.platforms.npu.backend.runtime import runtime, spawn_patch
    from vllm_gr.platforms.npu.gr.platform import AscendGRPlatform

    class ExternalNPU(GRPlatform):  # type: ignore[misc]
        device_type = "npu"

    monkeypatch.setattr(runtime, "install_npu_allocator_compat", lambda: False)
    monkeypatch.setattr(spawn_patch, "apply_npu_spawn_patch", lambda: False)
    key = "VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS"
    initial = os.environ.get(key)
    for platform, expected in ((AscendGRPlatform(), 15), (ExternalNPU(), None)):
        with monkeypatch.context() as env:
            # Record the original state even if the key was absent at test entry.
            env.setenv(key, "")
            env.delenv(key)
            platform.prepare_gr_engine()
            assert platform.device_type == "npu"
            assert os.environ.get(key) == ("15" if expected else None)
            core = SimpleNamespace(
                shutdown=Mock(), resources=SimpleNamespace(engine_manager=object())
            )
            config = SimpleNamespace(shutdown_timeout=0, device_config=platform)
            engine = SimpleNamespace(engine_core=core, vllm_config=config)
            shutdown_sync_engine(engine, worker_timeout=platform.worker_shutdown_timeout)
            core.shutdown.assert_called_once_with(timeout=expected)
        assert os.environ.get(key) == initial


pytestmark = pytest.mark.cpu_test
