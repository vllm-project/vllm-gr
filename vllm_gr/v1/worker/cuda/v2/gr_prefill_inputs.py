# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Double-buffered pinned H2D staging for V2 GR Prefill input preparation."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from vllm_gr.v1.worker.cuda.gr_inputs import PinnedHostSlotBuffers


class GRPrefillInputBuffers(PinnedHostSlotBuffers):
    """Double-buffered pinned H2D staging and constant views for GR Prefill inputs.

    Packs ``idx_mapping`` (int64) and ``query_start_loc`` (int32) into one
    pre-allocated 2-slot pinned ring buffer so GR Prefill avoids per-step pinned
    allocations, two separate H2D transfers, and constant-buffer kernel launches.

    Slot lifetime and capture contract:
    - The returned ``idx_mapping`` and ``staging_qsl`` views alias the selected
      device staging slot (alternating between slots 0 and 1).
    - ``h2d_done[slot]`` only orders host writes after the previous H2D copy for
      that slot; it does not synchronize with GPU kernels reading the aliased
      device views. Callers must ensure all GPU consumers of slot ``s`` have
      finished (or been ordered before the current stream) prior to reusing
      slot ``s`` two calls later (guaranteed at the V2 worker boundary because
      the scheduler drains the prior GR execution owner before admitting the
      next Prefill batch).
    - ``stage_and_upload`` must be called outside CUDA graph capture.
    """

    def __init__(self, max_num_reqs: int, device: torch.device | str) -> None:
        if type(max_num_reqs) is not int or max_num_reqs < 1:
            raise ValueError("max_num_reqs must be a positive integer")
        self.max_num_reqs = max_num_reqs
        self.device = torch.device(device)
        idx_words = 2 * max_num_reqs
        qsl_words = max_num_reqs + 1
        # Keep query_start_loc and slot stride 16-byte aligned (4 int32 words) so
        # Triton sees identical pointer alignment across slots 0 and 1.
        qsl_offset = (idx_words + 3) & ~3
        total_words = (qsl_offset + qsl_words + 3) & ~3
        super().__init__(total_words)
        self.device_staging = torch.empty((2, total_words), dtype=torch.int32, device=self.device)
        self._host_idx_np = [self.host[s, :idx_words].view(torch.int64).numpy() for s in (0, 1)]
        self._host_qsl_np = [
            self.host[s, qsl_offset : qsl_offset + qsl_words].numpy() for s in (0, 1)
        ]
        self._dev_idx = [self.device_staging[s, :idx_words].view(torch.int64) for s in (0, 1)]
        self._dev_qsl = [
            self.device_staging[s, qsl_offset : qsl_offset + qsl_words] for s in (0, 1)
        ]
        self.cu_num_logits = torch.arange(max_num_reqs + 1, device=self.device, dtype=torch.int32)
        self.expanded_local_pos = torch.zeros(max_num_reqs, device=self.device, dtype=torch.int32)
        self._next_slot = 0

    def stage_and_upload(
        self,
        idx_mapping_np: np.ndarray[Any, Any],
        num_scheduled_tokens_np: np.ndarray[Any, Any],
        num_tokens: int,
        num_reqs_padded: int,
    ) -> tuple[torch.Tensor, torch.Tensor, np.ndarray[Any, Any], torch.Tensor, torch.Tensor]:
        """Stage and enqueue one packed H2D copy for GR Prefill metadata.

        Rejects active CUDA graph capture before advancing ``_next_slot`` or
        writing pinned host memory. Callers must order reuse of a slot after
        the last GPU consumer of its returned ``idx_mapping`` / ``staging_qsl``
        views.
        """
        num_reqs = len(idx_mapping_np)
        if (
            not 1 <= num_reqs <= self.max_num_reqs
            or not num_reqs <= num_reqs_padded <= self.max_num_reqs
        ):
            raise ValueError("GR Prefill request count exceeds staging capacity")
        if (
            self.device.type == "cuda"
            and torch.cuda.is_initialized()
            and torch.cuda.is_current_stream_capturing()
        ):
            raise RuntimeError(
                "GRPrefillInputBuffers.stage_and_upload cannot run during CUDA graph capture"
            )
        slot = self._next_slot
        self._next_slot ^= 1
        self._wait_host_slot(slot)
        self._host_idx_np[slot][:num_reqs] = idx_mapping_np
        qsl_host = self._host_qsl_np[slot]
        qsl_host[0] = 0
        np.cumsum(num_scheduled_tokens_np, out=qsl_host[1 : num_reqs + 1])
        qsl_host[num_reqs + 1 :] = num_tokens
        query_start_loc_np = qsl_host[: num_reqs_padded + 1].copy()
        self._copy_host_slot(
            slot, self.device_staging[slot], torch.cuda.current_stream(self.device)
        )
        return (
            self._dev_idx[slot][:num_reqs],
            self._dev_qsl[slot],
            query_start_loc_np,
            self.cu_num_logits[: num_reqs + 1],
            self.expanded_local_pos[:num_reqs],
        )
