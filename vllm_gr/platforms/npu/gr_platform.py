# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""GR platform integration for the independently owned Ascend V2 runner."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import torch

from vllm_gr.config import GRConfig, resolve_candidate_width
from vllm_gr.config.models import ConstraintBackendKind, runtime_constraint_table
from vllm_gr.platforms.errors import GRDeviceRequestError
from vllm_gr.platforms.interface import GRPlatform

from .platform import AscendPlatform, require_v2_model_runner
from .runtime import check_runtime

OPTIONS_KEY = "ascend_gr"


def resolve_options(config):
    """Resolve Ascend-only options from native additional_config."""
    gr = GRConfig.from_vllm_config(config)
    if gr.npu_decode_execution == "cascade":
        raise ValueError("Native Ascend V2 supports only XAttention (xllm)")
    options = (config.additional_config or {}).get(OPTIONS_KEY, {})
    if not isinstance(options, Mapping) or options.keys() - {
        "stage_lm_head",
        "decode_graph_widths",
        "bsnd_capture_specs",
        "enable_static_kernel",
        "enable_super_kernel",
    }:
        raise ValueError("Unknown Ascend GR backend option")
    for key in ("stage_lm_head", "enable_static_kernel", "enable_super_kernel"):
        if type(options.get(key, False)) is not bool:
            raise ValueError(f"Ascend {key} must be a boolean")
    widths = options.get("decode_graph_widths", ())
    if not isinstance(widths, (list, tuple)) or any(
        type(width) is not int
        or width < 1
        or gr.beam_max_width is None
        or width > gr.beam_max_width
        for width in widths
    ):
        raise ValueError("decode_graph_widths must be positive and within Beam capacity")
    if len(set(widths) | {gr.beam_max_width}) > 8:
        raise ValueError("At most eight Beam graph widths may be captured")
    if not isinstance(options.get("bsnd_capture_specs", ""), str):
        raise ValueError("bsnd_capture_specs must use T,B;T,B format")
    table = runtime_constraint_table(gr)
    canonical = table is not None and table.enabled
    if table is not None and table.enabled:
        if table.backend not in (ConstraintBackendKind.AUTO, ConstraintBackendKind.PLATFORM):
            raise ValueError("Native Ascend constraints require backend: auto or platform")
        assert table.max_top_k is not None
        candidate_width = resolve_candidate_width(gr)
        if candidate_width > table.max_top_k:
            raise ValueError(
                f"candidate_width={candidate_width} exceeds constraint_table.max_top_k={table.max_top_k}"
            )
    if options.get("stage_lm_head") and not (canonical or gr.beam_sid_stage_vocab):
        raise ValueError("Stage LM Head needs a constraint or SID vocabulary")
    return dict(options)


class AscendGRPlatform(GRPlatform, AscendPlatform):
    native_platform_type = AscendPlatform
    backend_id = "ascend"
    canonical_constraint_backend = "platform"
    beam_attention_backend_cls = "vllm_gr.platforms.npu.attention.AscendAttentionBackend"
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

    def validate_user_kv_startup(self, config) -> None:
        from .user_kv import validate_ascend_user_kv_startup

        validate_ascend_user_kv_startup(config)

    def get_user_kv_graph_policy(self, executor):
        from .user_kv import load_ascend_user_kv_graph_policy

        return load_ascend_user_kv_graph_policy(executor)

    def validate_gr_request(self, config, request) -> None:
        if request is None:
            return  # Deployment capacity is validated by resolve_options.
        table = runtime_constraint_table(GRConfig.from_vllm_config(config))
        if table is None or not table.enabled:
            return
        params = request.beam_params
        widths = params.per_parent_beam_widths
        if widths is None:
            widths = (
                (params.candidate_width,)
                if params.candidate_width is not None
                else params.dynamic_beam_widths or (params.beam_width,)
            )
        assert table.max_top_k is not None
        if max(widths) > table.max_top_k:
            raise GRDeviceRequestError(
                f"candidate_width={max(widths)} exceeds constraint_table.max_top_k={table.max_top_k}"
            )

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
        from .ops.xllm import REQUIRED_OPS, require_ops

        report = check_runtime()
        require_ops(*REQUIRED_OPS)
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
