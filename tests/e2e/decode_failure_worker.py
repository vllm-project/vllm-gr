# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""Test-only startup refusal; real CUDA invalidation has an isolated kernel test."""

from typing import Any

from tests.e2e.test_modelrunner_stage_parity_gpu import OneRecParityWorkerExtension
from vllm_gr.v1.worker.cuda.v2.gpu_beam_stage_runner_v2 import CudaStageHooksV2

_forward_hidden = CudaStageHooksV2.forward_hidden


def _refuse_capture(
    self: Any, input_ids: Any, positions: Any, attention: Any, slot_mappings: Any, capture: bool
) -> Any:
    if capture:
        self.worker._test_decode_capture_refusals = (
            getattr(self.worker, "_test_decode_capture_refusals", 0) + 1
        )
        raise RuntimeError("operation not supported when stream is capturing (ST injection)")
    return _forward_hidden(self, input_ids, positions, attention, slot_mappings, capture)


CudaStageHooksV2.forward_hidden = _refuse_capture


class FailedDecodeWorkerExtension(OneRecParityWorkerExtension):
    def onerec_parity_snapshot(self) -> dict[str, Any]:
        snapshot: dict[str, Any] = super().onerec_parity_snapshot()
        if snapshot.get("retired"):
            # This test specifies KV bytes, so vLLM skips temporary profiling.
            # Startup refuses B=1 once, and serving must not retry capture.
            refusals = getattr(self.model_runner, "_test_decode_capture_refusals", 0)
            assert refusals == 1, f"expected one startup Decode capture refusal, got {refusals}"
            snapshot["decode_capture_refusals"] = refusals
        return snapshot
