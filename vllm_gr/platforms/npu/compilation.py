# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Load the optional TorchNPU Static Kernel runtime for ACL graph capture."""

from __future__ import annotations

import signal
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager


@contextmanager
def _preserve_shutdown_handlers() -> Iterator[None]:
    """Keep the caller's signal handlers across torch-npu's lazy compiler import."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    saved = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        yield
    finally:
        # The short npugraph_ex name is a lazy proxy. Only undo registrations
        # by the loaded compiler itself. Its atexit finalizer stays registered.
        module = sys.modules.get("torch_npu.dynamo.npugraph_ex")
        handler = getattr(module, "_signal_handler", None)
        if callable(handler):
            for sig, previous in saved.items():
                if previous is None or previous is handler:
                    continue
                if signal.getsignal(sig) is handler:
                    signal.signal(sig, previous)


def load_static_kernel():
    """Import the Static Kernel module without replacing EngineCore signal handlers."""
    with _preserve_shutdown_handlers():
        from npugraph_ex._acl_concrete_graph import static_kernel

    return static_kernel
