# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Stage contract completeness and ownership for CUDA ModelRunner V2."""

from types import SimpleNamespace

import pytest

from vllm_gr.v1.worker.cuda.gpu_stage_hooks import (
    CudaStageHooks,
    validate_stage_hooks_type,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_every_operation_is_abstract() -> None:
    """Each declared operation must be abstract, or omission stops failing."""
    assert CudaStageHooks.__abstractmethods__ == {
        "forward_hidden",
        "prefill_logits",
        "finish_native_output",
        "consume_native_state",
        "initialize_inputs",
        "decode_graph",
        "decode_logits",
        "consume_retirement_state",
    }


def test_incomplete_implementation_cannot_be_instantiated() -> None:
    """A missing operation fails at construction, on every device, without a checker."""

    class Incomplete(CudaStageHooks):  # type: ignore[misc]
        pass

    with pytest.raises(TypeError, match="abstract"):
        Incomplete(SimpleNamespace())


def test_validate_rejects_a_different_hooks_class() -> None:
    """One Worker keeps one concrete hooks type for its whole lifetime."""

    from vllm_gr.v1.worker.cuda.v2.gpu_beam_stage_runner_v2 import CudaStageHooksV2

    class Other(CudaStageHooksV2):  # type: ignore[misc]
        pass

    hooks = CudaStageHooksV2(SimpleNamespace())
    validate_stage_hooks_type(hooks, CudaStageHooksV2)
    with pytest.raises(ValueError, match="cannot change"):
        validate_stage_hooks_type(hooks, Other)


def test_implementations_subclass_the_contract() -> None:
    """The CUDA runner must inherit the ABC, not merely match it structurally."""
    from vllm_gr.v1.worker.cuda.v2.gpu_beam_stage_runner_v2 import CudaStageHooksV2

    assert issubclass(CudaStageHooksV2, CudaStageHooks)
    assert not CudaStageHooksV2.__abstractmethods__
