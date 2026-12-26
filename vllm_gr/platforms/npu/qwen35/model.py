# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Single-session Qwen3.5 text execution using the native vLLM decoder and loader."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.models.qwen3_5 import Qwen3_5MoeForCausalLM

from .cann_conv import four_tap

if TYPE_CHECKING:
    from .delta_decode import GDNDelta


@GemmaRMSNorm.register_oot
class AscendBeamGemmaNorm(GemmaRMSNorm):
    """Keep native parameter construction and opt in only this Beam decoder."""

    beam_enabled = False

    def forward(self, x, residual=None):
        if not self.beam_enabled:
            return super().forward(x, residual)
        import torch_npu

        eps = self.variance_epsilon
        if residual is None:
            return torch_npu.npu_gemma_rms_norm(x.contiguous(), self.weight, eps)[0]
        # This fast path uses the checkpoint dtype for the offset weight.
        # Recompute it from the parameter so an in-place reload is visible.
        y, _, skip = torch_npu.npu_add_rms_norm(x, residual, self.weight.to(x.dtype) + 1.0, eps)
        return y, skip


@QwenGatedDeltaNetAttention.register_oot
class AscendGDN(QwenGatedDeltaNetAttention):
    """Reuse upstream projections and parameter loaders with session-owned state."""

    beam_enabled = False
    direct_prefill = False
    # Set only while recording a fixed three-stage graph.
    delta_step: int | None = None
    state: tuple[torch.Tensor, torch.Tensor | GDNDelta] | None = None
    parents: torch.Tensor | None = None

    def get_kv_cache_config(self, vllm_config):
        # Beam owns the recurrent state, outside the paged GQA cache.
        return None if self.beam_enabled else super().get_kv_cache_config(vllm_config)

    def forward(self, hidden_states):
        if not self.beam_enabled:
            return super().forward(hidden_states)
        x = hidden_states
        n = x.shape[0]
        key_dim, value_dim = self.key_dim, self.value_dim
        conv_dim = 2 * key_dim + value_dim
        prefill = self.parents is None
        own_history = self.direct_prefill
        direct = (
            own_history
            and prefill
            and self.quant_config is None
            and x.dtype == torch.bfloat16
            and self.in_proj_qkvz.bias is None
            and self.in_proj_qkvz.weight.shape == (conv_dim + value_dim, x.shape[1])
            and self.in_proj_qkvz.weight.dtype == x.dtype
        )
        if direct:
            self.layout_calls = getattr(self, "layout_calls", 0) + 1
            # Split the flat [Q,K,V,Z] weights by row so both projections are contiguous.
            w_qkv, w_z = self.in_proj_qkvz.weight.split([conv_dim, value_dim], dim=0)
            mixed, z = F.linear(x, w_qkv), F.linear(x, w_z)
        else:
            packed, _ = self.in_proj_qkvz(x)
            mixed, z = packed.split([conv_dim, value_dim], dim=-1)
        b, a = self.in_proj_ba(x)[0].chunk(2, dim=-1)
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias.float())
        beta = b.float().sigmoid().to(x.dtype)
        if prefill:
            conv = x.new_zeros((1, 3, conv_dim))
            prior = x.new_zeros((1, self.num_v_heads, self.head_v_dim, self.head_k_dim))
        else:
            if self.state is None:
                raise RuntimeError("GDN decode requires a live prompt state")
            conv = self.state[0].index_select(0, self.parents)
            prior = self.state[1]
        weight = self.conv1d.weight.reshape(conv_dim, 4).t().contiguous()
        # Both new_zeros and index_select give this beam a private history.
        y, conv = four_tap(mixed, weight, conv, prefill=prefill, own_history=own_history)
        self.native_conv_calls = getattr(self, "native_conv_calls", 0) + 1
        import torch_npu

        # L2(x, eps) = RMSNorm(x, gamma=1/sqrt(d), eps/d).
        d = self.head_k_dim
        gamma = x.new_full((d,), d**-0.5, dtype=torch.float32)
        if direct:
            # Separate norms produce contiguous TND inputs without another QK copy.
            q, k, v = y.split([key_dim, key_dim, value_dim], dim=-1)
            q, _ = torch_npu.npu_rms_norm(q.contiguous().view(n, -1, d), gamma, 1e-6 / d)
            k, _ = torch_npu.npu_rms_norm(k.contiguous().view(n, -1, d), gamma, 1e-6 / d)
        else:
            qk, v = y.split([2 * key_dim, value_dim], dim=-1)
            qk, _ = torch_npu.npu_rms_norm(qk.contiguous().view(n, -1, d), gamma, 1e-6 / d)
            q, k = (t.contiguous() for t in qk.chunk(2, dim=1))
        v = v.contiguous().view(n, -1, d)
        gates = dict(beta=beta.contiguous(), g=g.contiguous(), scale=d**-0.5)
        if prefill:
            lengths = torch.full((1,), n, dtype=torch.int32, device=x.device)
            o, state = torch_npu.npu_chunk_gated_delta_rule(
                q, k, v, initial_state=prior, actual_seq_lengths=lengths, **gates
            )
        elif self.delta_step is not None:
            from .delta_decode import delta_decode

            o, state = delta_decode(
                q, k, v, gates["g"], gates["beta"], prior, self.parents, step=self.delta_step
            )
        else:
            # CANN updates the recurrent state in place. Siblings need private rows.
            state = prior.index_select(0, self.parents)
            slots = torch.arange(n, dtype=torch.int32, device=x.device)
            lengths = torch.ones(n, dtype=torch.int32, device=x.device)
            o = torch_npu.npu_recurrent_gated_delta_rule(
                q, k, v, state, actual_seq_lengths=lengths, ssm_state_indices=slots, **gates
            )
        self.state = conv, state
        self.parents = None
        f, _ = torch_npu.npu_rms_norm(o, self.norm.weight, self.layer_norm_epsilon)
        f = f * F.silu(z.view_as(f))
        return self.out_proj(f.reshape(n, -1))[0]


class AscendQwen35MoeForCausalLM(Qwen3_5MoeForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        if vllm_config.parallel_config.tensor_parallel_size != 1:
            raise NotImplementedError("Qwen3.5 MoE Beam requires a single NPU")
        config = vllm_config.model_config.hf_text_config
        if (
            config.linear_conv_kernel_dim != 4
            or config.linear_num_value_heads != 2 * config.linear_num_key_heads
            or config.linear_value_head_dim != config.linear_key_head_dim
            or config.head_dim != 256
            or getattr(config, "linear_allow_neg_eigval", False)
            or getattr(config, "output_gate_type", "silu") not in ("silu", "swish")
        ):
            raise NotImplementedError("Unsupported Qwen3.5 GDN or GQA geometry")
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        from .moe import configure_beam_moe

        for module in self.modules():
            if isinstance(module, AscendBeamGemmaNorm):
                module.beam_enabled = True

        configure_beam_moe(self, vllm_config)
        self.gdn_layers = tuple(m for m in self.modules() if isinstance(m, AscendGDN))
        if len(self.gdn_layers) != config.layer_types.count("linear_attention"):
            raise RuntimeError("Qwen3.5 requires the Ascend GDN implementation")

        # Registration is process-wide. Activate only this model's flat GDN layers.
        for layer in self.gdn_layers:
            if layer.gqa_interleaved_layout:
                raise NotImplementedError("Qwen3.5 Beam requires flat GDN projections")
            layer.beam_enabled = True
            layer.direct_prefill = not vllm_config.model_config.enforce_eager

    def load_weights(self, weights):
        text = ((k, v) for k, v in weights if not k.startswith("model.visual."))
        return super().load_weights(text)

    def reorder_gdn_state(self, parent_indices):
        # Each GDN layer uses the same ancestry as the suffix KV bank.
        parents = parent_indices.reshape(-1).long()
        for layer in self.gdn_layers:
            layer.parents = parents

    def clear_gdn_state(self):
        for layer in self.gdn_layers:
            layer.parents = layer.state = None
