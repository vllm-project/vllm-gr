# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""GR platform integration for the independently owned Ascend V2 runner."""

from __future__ import annotations

from dataclasses import replace

from vllm_gr.platforms.interface import GRPlatform

from .. import require_v2_model_runner
from ..backend import config as backend_config
from ..backend.platform import WORKER_CLS, AscendPlatform
from ..backend.runtime.runtime import (
    check_runtime,
    check_triton_environment,
    prepare_runtime,
)
from .admission import validate_gr_request
from .config import resolve_options


class AscendGRPlatform(GRPlatform, AscendPlatform):
    native_platform_type = AscendPlatform
    backend_id = "ascend"
    canonical_constraint_backend = "platform"
    beam_attention_backend_cls = (
        "vllm_gr.platforms.npu.backend.attention.backend.AscendAttentionBackend"
    )
    default_use_v2_model_runner = True
    default_worker_decision = True
    requires_beam_only = True
    requires_custom_beam_attention = True
    supports_unconstrained = True
    supports_dynamic_width = True
    supports_sid_stage_vocab = True
    supports_online_trie_reload = True

    def get_gr_worker_cls(self) -> str:
        return WORKER_CLS

    def check_and_update_gr_config(self, config) -> None:
        require_v2_model_runner(config)
        resolve_options(config)

    def validate_user_kv_startup(self, config) -> None:
        from .user_kv import validate_ascend_user_kv_startup

        validate_ascend_user_kv_startup(config)

    def get_user_kv_graph_policy(self, executor):
        from .user_kv import load_ascend_user_kv_graph_policy

        return load_ascend_user_kv_graph_policy(executor)

    def validate_gr_request(self, config, request) -> None:
        validate_gr_request(config, request)

    def get_beam_limits(self, config):
        heads, size = self.beam_kv_geometry(config)
        return replace(
            super().get_beam_limits(config),
            runner_generation="v2",
            retain_candidate_widths=True,
            max_decode_rows=config.scheduler_config.max_num_batched_tokens,
            local_kv_heads=heads,
            head_size=size,
        )

    def check_environment(self):
        from ..backend.ops.xllm.loader import REQUIRED_OPS, require_ops

        report = check_runtime()
        require_ops(*REQUIRED_OPS)
        return report

    def check_cli_environment(self):
        return check_triton_environment(self.check_environment())

    def prepare_gr_engine(self) -> int:
        patch_count, self.worker_shutdown_timeout = prepare_runtime()
        return patch_count

    def get_attention_execution(self):
        from ..backend.ops.xllm import xattention

        return xattention

    def beam_kv_geometry(self, config):
        hf = config.model_config.hf_config
        return hf.num_key_value_heads, hf.head_dim

    def validate_constraint_backend(self, *, device, dtype, max_rows, max_top_k):
        backend_config.validate_constraint_backend(device=device, dtype=dtype, max_top_k=max_top_k)

    def create_constraint_backend(self, table, *, device, dtype, max_rows, max_top_k):
        from ..backend.beam.constraints import AscendConstraintBackend

        self.validate_constraint_backend(
            device=device, dtype=dtype, max_rows=max_rows, max_top_k=max_top_k
        )
        return AscendConstraintBackend(
            table,
            device=device,
            dtype=dtype,
            max_rows=max_rows,
            max_top_k=max_top_k,
        )

    def release_accelerator_memory(self):
        from ..backend.runtime.memory import release_accelerator_memory

        release_accelerator_memory()
