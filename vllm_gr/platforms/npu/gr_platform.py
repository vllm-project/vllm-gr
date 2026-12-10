# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""GR platform integration for the independently owned Ascend V2 runner."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import torch

from vllm_gr.config import GRConfig
from vllm_gr.config.models import runtime_constraint_table
from vllm_gr.platforms.interface import GRPlatform

from .platform import AscendPlatform, require_v2_model_runner
from .runtime import check_runtime

OPTIONS_KEY = "ascend_gr"


def resolve_options(config):
    """Resolve Ascend-only options from native additional_config."""
    gr = GRConfig.from_vllm_config(config)
    options = (config.additional_config or {}).get(OPTIONS_KEY, {})
    if not isinstance(options, Mapping) or options.keys() - {
        "enable_static_kernel",
        "enable_super_kernel",
    }:
        raise ValueError("Unknown Ascend GR backend option")
    if any(
        type(options.get(key, False)) is not bool
        for key in (
            "enable_static_kernel",
            "enable_super_kernel",
        )
    ):
        raise ValueError("Ascend backend switches must be booleans")
    table = runtime_constraint_table(gr)
    canonical = table is not None and table.enabled
    if gr.beam_sid_stage_vocab and canonical:
        raise ValueError("SID family selection is for unconstrained Beam")
    if gr.beam_sid_stage_vocab and gr.beam_max_decode_steps > 3:
        raise ValueError("SID stage vocabulary supports at most three selection stages")
    return {
        **options,
        "sid_stage_vocab": gr.beam_sid_stage_vocab,
        "stage_lm_head": gr.deployment.npu_stage_lm_head and (canonical or gr.beam_sid_stage_vocab),
        "decode_graph_widths": gr.beam_graph_widths or (),
        "bsnd_capture_specs": gr.deployment.npu_bsnd_capture_specs,
    }


class AscendGRPlatform(GRPlatform, AscendPlatform):
    native_platform_type = AscendPlatform
    backend_id = "ascend"
    canonical_constraint_backend = "platform"
    beam_attention_backend_cls = "vllm_gr.platforms.npu.attention.AscendAttentionBackend"
    requires_beam_attention = True
    default_use_v2_model_runner = True
    default_worker_decision = True
    supports_unconstrained = True
    supports_dynamic_width = True
    supports_sid_stage_vocab = True
    supports_online_trie_reload = True

    def get_gr_worker_cls(self) -> str:
        return "vllm_gr.platforms.npu.worker.AscendWorker"

    def check_and_update_gr_config(self, config) -> None:
        require_v2_model_runner(config)
        resolve_options(config)

    def validate_gr_request(self, config, request) -> None:
        if request is None or request.beam_params.per_parent_beam_widths is None:
            return
        table = runtime_constraint_table(GRConfig.from_vllm_config(config))
        if (
            table is not None
            and table.enabled
            and table.max_top_k is not None
            and max(request.beam_params.per_parent_beam_widths) > table.max_top_k
        ):
            from vllm_gr.platforms.errors import GRDeviceRequestError

            raise GRDeviceRequestError(
                f"per_parent_beam_widths exceed constraint table max_top_k={table.max_top_k}"
            )

    def validate_user_kv_startup(self, config) -> None:
        from .user_kv import validate_ascend_user_kv_startup

        validate_ascend_user_kv_startup(config)

    def get_user_kv_graph_policy(self, executor):
        from .user_kv import load_ascend_user_kv_graph_policy

        return load_ascend_user_kv_graph_policy(executor)

    def get_beam_limits(self, config):
        heads, size = self.beam_kv_geometry(config)
        return replace(
            super().get_beam_limits(config),
            runner_generation="v2",
            max_decode_rows=config.scheduler_config.max_num_batched_tokens,
            local_kv_heads=heads,
            head_size=size,
        )

    def check_environment(self):
        from .ops.xattention import is_available

        report = check_runtime()
        if not is_available():
            raise RuntimeError("Ascend GR requires xLLM cache_unshared_kv and XAttention")
        return report

    def prepare_gr_engine(self) -> int:
        from .runtime import install_npu_allocator_compat

        return int(install_npu_allocator_compat())

    def get_attention_execution(self):
        from .ops import xattention

        return xattention

    def beam_kv_geometry(self, config):
        hf = config.model_config.hf_config
        return hf.num_key_value_heads, hf.head_dim

    def validate_constraint_backend(self, *, device, dtype, max_rows, max_top_k):
        if device.type != "npu" or dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("Ascend constraints require NPU FP16/BF16")
        if not 1 <= max_top_k <= 256:
            raise ValueError("Ascend Constraint Top-K supports at most 256 candidates")

    def create_constraint_backend(self, table, *, device, dtype, max_rows, max_top_k):
        from .candidates import AscendConstraintBackend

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
        if torch.npu.is_initialized():
            torch.npu.synchronize()
            torch.npu.empty_cache()
