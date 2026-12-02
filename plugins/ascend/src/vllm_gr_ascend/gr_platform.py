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

from .platform import AscendPlatform
from .runtime import check_runtime

OPTIONS_KEY = "ascend_gr"


def resolve_options(config):
    """Resolve Ascend-only options from native additional_config."""
    gr = GRConfig.from_vllm_config(config)
    options = (config.additional_config or {}).get(OPTIONS_KEY, {})
    if not isinstance(options, Mapping) or options.keys() - {
        "sid_stage_vocab",
        "stage_lm_head",
        "decode_graph_widths",
        "bsnd_capture_specs",
    }:
        raise ValueError("Unknown Ascend GR backend option")
    if any(
        type(options.get(key, False)) is not bool for key in ("sid_stage_vocab", "stage_lm_head")
    ):
        raise ValueError("Ascend stage vocabulary options must be booleans")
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
    if options.get("sid_stage_vocab") and canonical:
        raise ValueError("SID family selection is for unconstrained Beam")
    if options.get("stage_lm_head") and not (canonical or options.get("sid_stage_vocab")):
        raise ValueError("Stage LM Head needs a constraint or SID vocabulary")
    if options.get("sid_stage_vocab") and gr.beam_max_decode_steps > 3:
        raise ValueError("SID stage vocabulary supports at most three selection stages")
    return dict(options)


class AscendGRPlatform(GRPlatform, AscendPlatform):
    native_platform_type = AscendPlatform
    backend_id = "ascend"
    canonical_constraint_backend = "ascend"
    beam_attention_layout = "LBNHC"
    default_worker_decision = True
    supports_unconstrained = True
    supports_dynamic_width = True
    supports_sid_stage_vocab = True
    supports_online_trie_reload = True

    def get_gr_worker_cls(self) -> str:
        return "vllm_gr_ascend.worker.AscendWorker"

    def check_and_update_gr_config(self, config) -> None:
        resolve_options(config)

    def get_beam_limits(self, config):
        heads, size = self.beam_kv_geometry(config)
        return replace(
            super().get_beam_limits(config),
            runner_generation="v2",
            max_decode_rows=config.scheduler_config.max_num_batched_tokens,
            local_kv_heads=heads,
            head_size=size,
        )

    @classmethod
    def get_gr_attention_backend_cls(cls, selected_backend, attn_selector_config, num_heads=None):
        # Owned native attention handles Prefill and Beam Decode. CUSTOM
        # requests select that same backend via the shared GR seam.
        if selected_backend is not None and selected_backend.name == "CUSTOM":
            selected_backend = None
        return AscendPlatform.get_attn_backend_cls(
            selected_backend, attn_selector_config, num_heads
        )

    def check_environment(self):
        from .ops.xattention import is_available

        report = check_runtime()
        if not is_available():
            raise RuntimeError("Ascend GR requires xLLM cache_unshared_kv and XAttention")
        return report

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
            max_rows=max_rows,
            max_top_k=max_top_k,
        )

    def release_accelerator_memory(self):
        if torch.npu.is_initialized():
            torch.npu.synchronize()
            torch.npu.empty_cache()
