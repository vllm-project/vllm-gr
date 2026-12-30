# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Single-rank eager Qwen3 MoE expert execution on Ascend."""

from __future__ import annotations

import torch
from vllm.config.vllm import get_current_vllm_config_or_none
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod,
)


def _pack_mxfp8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    import torch_npu

    packed, scale = torch_npu.npu_dynamic_mx_quant(weight, dst_type=torch.float8_e4m3fn)
    return packed.transpose(1, 2), scale.transpose(1, 2)


def _scale_pairs(scale: torch.Tensor) -> torch.Tensor:
    if scale.ndim == 2:
        return scale.reshape(scale.shape[0], -1, 2)
    return scale


def _mxfp8_experts(
    layer: torch.nn.Module,
    hidden: torch.Tensor,
    scale: torch.Tensor,
    counts: torch.Tensor,
) -> torch.Tensor:
    import torch_npu

    scale_dtype = torch_npu.float8_e8m0fnu
    activated, activated_scale = torch_npu.npu_grouped_matmul_swiglu_quant_v2(
        x=hidden,
        weight=[layer.w13_weight],
        weight_scale=[layer._mxfp8_gate_scale],
        x_scale=_scale_pairs(scale),
        group_list=counts.cumsum(0),
        group_list_type=0,
        dequant_mode=2,
        dequant_dtype=torch.float32,
        quant_mode=2,
        quant_dtype=torch.float8_e4m3fn,
        weight_scale_dtype=scale_dtype,
        x_scale_dtype=scale_dtype,
    )
    return torch_npu.npu_grouped_matmul(
        x=[activated],
        weight=[layer.w2_weight],
        scale=[layer._mxfp8_down_scale],
        per_token_scale=[_scale_pairs(activated_scale)],
        scale_dtype=scale_dtype,
        per_token_scale_dtype=scale_dtype,
        output_dtype=torch.bfloat16,
        split_item=2,
        group_list_type=1,
        group_type=0,
        group_list=counts,
    )[0]


@UnquantizedFusedMoEMethod.register_oot
class AscendUnquantizedFusedMoEMethod(UnquantizedFusedMoEMethod):
    """Keep the native expert weights and use the Ascend local expert ABI."""

    @property
    def is_monolithic(self) -> bool:
        return True

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if (
            layer.activation is not MoEActivation.SILU
            or layer.scoring_func != "softmax"
            or layer.use_grouped_topk
            or layer.e_score_correction_bias is not None
            or layer.custom_routing_function is not None
            or layer.apply_router_weight_on_input
            or self.moe.has_bias
        ):
            raise NotImplementedError(
                "Ascend unquantized MoE supports bias-free Qwen3-style "
                "softmax routing and SiLU gated experts"
            )
        super().process_weights_after_loading(layer)
        config = get_current_vllm_config_or_none()
        options = (config.additional_config or {}).get("ascend_gr", {}) if config else {}
        if options.get("enable_moe_mxfp8"):
            if (
                layer.w13_weight.dtype != torch.bfloat16
                or layer.w2_weight.dtype != torch.bfloat16
                or layer.w13_weight.shape[2] % 64
                or layer.w2_weight.shape[2] % 64
            ):
                raise ValueError("Ascend MXFP8 MoE requires BF16 expert weights aligned to 64")
            layer.w13_weight.data, gate_scale = _pack_mxfp8(layer.w13_weight.data)
            layer.w2_weight.data, down_scale = _pack_mxfp8(layer.w2_weight.data)
            layer.register_buffer("_mxfp8_gate_scale", gate_scale, persistent=False)
            layer.register_buffer("_mxfp8_down_scale", down_scale, persistent=False)
            return
        # The vLLM checkpoint loader writes [E, 2I, H] and [E, H, I].
        # Ascend grouped matmul consumes [E, H, 2I] and [E, I, H].
        layer.w13_weight.data = layer.w13_weight.data.transpose(1, 2).contiguous()
        layer.w2_weight.data = layer.w2_weight.data.transpose(1, 2).contiguous()

    def apply_monolithic(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        import torch_npu

        hidden = x.reshape(-1, x.shape[-1])
        logits = router_logits.reshape(-1, router_logits.shape[-1])
        scores = logits.float().softmax(dim=-1)
        topk_weights, topk_ids = scores.topk(layer.top_k, dim=-1)
        if layer.renormalize:
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        topk_weights = topk_weights * layer.routed_scaling_factor
        topk_ids = topk_ids.to(torch.int32)

        num_experts = layer.global_num_experts
        mxfp8 = hasattr(layer, "_mxfp8_gate_scale")
        routed, expanded_row_idx, expert_tokens, scale = torch_npu.npu_moe_init_routing_v2(
            hidden,
            topk_ids,
            scale=None,
            active_num=hidden.shape[0] * layer.top_k,
            expert_num=num_experts,
            expert_tokens_num_type=1,
            expert_tokens_num_flag=True,
            active_expert_range=[0, num_experts],
            quant_mode=3 if mxfp8 else -1,
        )
        # Count-mode group list includes experts with zero routed tokens.
        counts = expert_tokens.to(torch.int64)
        if mxfp8:
            down = _mxfp8_experts(layer, routed, scale, counts)
        else:
            gate_up = torch_npu.npu_grouped_matmul(
                x=[routed],
                weight=[layer.w13_weight],
                bias=None,
                split_item=2,
                group_list_type=1,
                group_type=0,
                group_list=counts,
            )[0]
            activated = torch_npu.npu_swiglu(gate_up)
            down = torch_npu.npu_grouped_matmul(
                x=[activated],
                weight=[layer.w2_weight],
                bias=None,
                split_item=2,
                group_list_type=1,
                group_type=0,
                group_list=counts,
            )[0]
        combined = torch_npu.npu_moe_token_unpermute(
            permuted_tokens=down,
            sorted_indices=expanded_row_idx.abs(),
            probs=topk_weights.to(down.dtype),
        )
        return combined.reshape(x.shape)
