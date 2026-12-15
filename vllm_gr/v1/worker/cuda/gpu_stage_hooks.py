# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""ModelRunner V2 operations used by the shared CUDA stage core.

The abstract base class checks completeness before Worker admission.
The class-side Protocol checks constructor compatibility at binding sites.
This module has no runtime CUDA imports.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    import torch

    from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import (
        BeamRequestBinding,
        GPUBeamStageRunner,
    )


class CudaStageHooks(ABC):
    """Adapt native V2 execution while the core owns stage and session lifetime."""

    def __init__(self, worker: Any) -> None:
        self.worker = worker

    @abstractmethod
    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attention: Any,
        slot_mappings: Any,
        capture: bool,
    ) -> torch.Tensor:
        """Forward the supplied physical rows, preserving row order and device."""

    @abstractmethod
    def prefill_logits(
        self, original: Callable[..., Any], scheduler_output: Any, *args: Any, **kwargs: Any
    ) -> torch.Tensor:
        """Return one logits row per logical member in GR request order.

        Consume native Prefill output, clear its pending state and update
        counters normally advanced by the sampler. Use actual query lengths,
        including after a Prefix Cache hit. GR admission requires complete,
        output-producing Prefill and does not enable Chunked Prefill.
        """

    @abstractmethod
    def finish_native_output(self) -> None:
        """Drop native result references after GR output work has been submitted.

        Called before clearing the pending dispatch, including cancelled
        dispatches. Earlier execute, sampling or output-submission failures
        must not reach this operation. A hook failure propagates without
        clearing pending or returning a successful receipt.

        This neither waits for GPU/output consumers nor releases GR resources.
        It does not advance native counters: V2's earlier Prefill consumption
        and bookkeeping remain in prefill_logits.
        """

    @abstractmethod
    def consume_native_state(self, scheduler_output: Any) -> None:
        """Apply native request/KV bookkeeping exactly once for this dispatch."""

    @abstractmethod
    def initialize_inputs(self, owner: GPUBeamStageRunner, rows: int) -> None:
        """Bind fixed Worker storage whose addresses remain valid through replay."""

    @abstractmethod
    def decode_graph(self, batch_size: int, beam_width: int) -> Any:
        """Select the Decode graph registry for this batch and width."""

    @abstractmethod
    def decode_logits(self, owner: GPUBeamStageRunner) -> torch.Tensor | None:
        """Return Decode logits after the core has prepared owner.inputs.

        With vocabulary slicing, return None and publish staged owner.hidden
        and owner._active_slice_cols for sampling. Staged hidden states must
        remain valid when another graph replay overwrites its output buffer.
        Unsupported capture may fall back only after cleanup and device health checks;
        unexpected missing graphs and programming errors remain fatal.
        """

    @abstractmethod
    def consume_retirement_state(
        self, scheduler_output: Any, bindings: tuple[BeamRequestBinding, ...]
    ) -> None:
        """Consume retirement bookkeeping, including all native batch members."""


class CudaStageHooksType(Protocol):
    """Check the class constructor at each binding.

    ``type[CudaStageHooks]`` alone permits subclasses with incompatible
    constructors. Keep this callable boundary separate from the runtime ABC.
    """

    def __call__(self, worker: Any) -> CudaStageHooks: ...


def validate_stage_hooks_type(hooks: CudaStageHooks, hooks_type: CudaStageHooksType) -> None:
    """Reject a different hooks class when reusing an active or released owner.

    The ABC guarantees both classes implement the same operations; this only
    enforces the lifetime rule that one Worker keeps one concrete hooks type.
    """
    expected_hooks_type: object = hooks_type
    if type(hooks) is not expected_hooks_type:
        raise ValueError("GR execution hooks cannot change during the runner lifetime")
