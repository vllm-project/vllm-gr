# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""GR receipts carried by native model runner outputs."""

from collections.abc import Iterable

from vllm.v1.outputs import ModelRunnerOutput

from vllm_gr.v1.beam.dispatch import (
    GR_BATCH_RESULT_ATTR,
    GR_RETIRE_RESULT_ATTR,
    GR_WORKER_RESULT_ATTR,
)


class GRModelRunnerOutput(ModelRunnerOutput):  # type: ignore[misc]
    """Carry stage, batch and retirement receipts across executor IPC.

    Forward the original output. dataclasses.replace reconstructs only the
    inherited dataclass fields and drops all three GR slots.
    """

    __slots__ = (GR_WORKER_RESULT_ATTR, GR_BATCH_RESULT_ATTR, GR_RETIRE_RESULT_ATTR)

    @classmethod
    def logical(cls, ids: Iterable[str] = (), *, rejected: bool = False) -> "GRModelRunnerOutput":
        """Build one placeholder per accepted request, or empty rows for rejection."""
        req_ids = list(ids)
        return cls(
            req_ids=req_ids,
            sampled_token_ids=[[] if rejected else [0] for _ in req_ids],
        )
