# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Worker preflight and session-scoped CUDA allowlist views."""

from __future__ import annotations

from contextlib import ExitStack
from typing import Any

import torch

from vllm_gr.config import GRConfig
from vllm_gr.constraints.cuda_backend import CUDAConstraintBackend
from vllm_gr.constraints.packed_cuda_allowlist import PackedBuilder
from vllm_gr.constraints.versioned_table import current_backend
from vllm_gr.v1.beam.batch_contracts import PackedSIDPayload


class PackedSIDWorkerExtension:
    """Opt in to dynamic SID roots on a single local CUDA Beam worker."""

    def prepare_sid_builder(self: Any) -> int:
        """Validate once before submission, outside scheduler and KV ownership."""
        from vllm.tokenizers import cached_tokenizer_from_config

        runner = self.model_runner
        base = current_backend(getattr(runner, "constraint_backend", None))
        cfg = GRConfig.from_vllm_config(runner.vllm_config)
        if (
            not isinstance(base, CUDAConstraintBackend)
            or base.info.table_metadata.trie_count < 2
            or cfg.deployment.head_slice != 0
            or cfg.deployment.prefill_graph_enabled
        ):
            raise ValueError("allowlists require a CUDA multi-Trie, eager Prefill and head_slice=0")
        if getattr(runner, "_sid_builder", None) is None:
            tokenizer = cached_tokenizer_from_config(runner.model_config)
            runner._sid_builder = PackedBuilder(
                tokenizer.get_vocab(), base, capture=not runner.model_config.enforce_eager
            )
        return int(base.info.table_metadata.trie_count)


class SessionTable:
    """Own a temporary view until the last consumer has drained."""

    def __init__(self, runner: Any, payload: PackedSIDPayload, base: CUDAConstraintBackend):
        builder: PackedBuilder = runner._sid_builder
        self.ready = torch.Event()
        with ExitStack() as stack:
            self.backend = stack.enter_context(builder.borrow(payload, base))
            self.ready.record(torch.cuda.current_stream(builder.device))
            self.lease = stack.pop_all()

    def resolve(self) -> CUDAConstraintBackend:
        torch.cuda.current_stream().wait_event(self.ready)
        return self.backend

    def close(self) -> None:
        self.lease.close()
