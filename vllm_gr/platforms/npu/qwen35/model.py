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
from vllm.model_executor.models.qwen3_5 import Qwen3_5ForCausalLM

from vllm_gr.models import get_beam_model_spec

from ..soc import supports_qwen35_dense
from .cann_conv import four_tap
from .config import MAX_DELTA_DECODE_STEPS, supports_dense
from .gdn import gdn_decode, gdn_prefill

_QK_L2_EPS = 1e-6

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..ops.gdn_kernel import GDNDelta


def _select_delta_decode(config, dtype: torch.dtype, soc: int):
    """Keep the full recurrent state for unsupported layouts or runtimes."""
    if (
        not supports_qwen35_dense(soc)
        or dtype != torch.bfloat16
        or config.linear_value_head_dim != config.linear_key_head_dim
        or (
            config.linear_num_key_heads,
            config.linear_num_value_heads,
            config.linear_key_head_dim,
        )
        != (16, 16, 128)
    ):
        return None
    from ..ops.gdn_kernel import delta_decode

    return delta_decode


@GemmaRMSNorm.register_oot
class AscendBeamGemmaNorm(GemmaRMSNorm):
    """Keep native parameter construction and opt in only this Beam decoder."""

    beam_enabled = False
    _add_norm = None

    def enable_beam(self, soc: int) -> None:
        self.beam_enabled = True
        if supports_qwen35_dense(soc):
            from ..ops.gemma_norm import add_gemma_norm

            self._add_norm = add_gemma_norm

    def forward(self, x, residual=None):
        if not self.beam_enabled:
            return super().forward(x, residual)
        import torch_npu

        eps = self.variance_epsilon
        if residual is None:
            return torch_npu.npu_gemma_rms_norm(x.contiguous(), self.weight, eps)[0]
        # CANN AddRmsNorm requires gamma in the input dtype. Gemma must add
        # the weight offset in FP32 and round only after normalization.
        if self._add_norm is not None:
            result = self._add_norm(x, residual, self.weight, eps)
            if result is not None:
                return result
        return super().forward_native(x, residual)


@QwenGatedDeltaNetAttention.register_oot
class AscendGDN(QwenGatedDeltaNetAttention):
    """Reuse upstream projections and parameter loaders with session-owned state."""

    beam_enabled = False
    graph_enabled = False
    terminal_conv_scratch: torch.Tensor | None = None
    delta_step: int | None = None
    delta_decode: Callable[..., tuple[torch.Tensor, GDNDelta]] | None = None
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
        packed, _ = self.in_proj_qkvz(x)
        mixed, z = packed.split([conv_dim, value_dim], dim=-1)
        b, a = self.in_proj_ba(x)[0].chunk(2, dim=-1)
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias.float())
        beta = b.float().sigmoid().to(x.dtype)
        prefill = self.parents is None
        scratch = getattr(self, "terminal_conv_scratch", None)
        if prefill:
            conv = x.new_zeros((1, 3, conv_dim))
        else:
            if self.state is None:
                raise RuntimeError("GDN decode requires a live prompt state")
            # D1 keeps one history per parent. D2 writes private child rows
            # into the same terminal buffer across layers on this stream.
            if scratch is None:
                conv = self.state[0].index_select(0, self.parents)
            else:
                if (
                    not self.graph_enabled
                    or self.delta_step != MAX_DELTA_DECODE_STEPS - 1
                    or scratch.shape != (n, 3, conv_dim)
                ):
                    raise RuntimeError("Invalid terminal Qwen3.5 convolution scratch")
                torch.index_select(self.state[0], 0, self.parents, out=scratch)
                conv = scratch
            prior = self.state[1]
        weight = self.conv1d.weight.reshape(conv_dim, 4).t().contiguous()
        y, conv = four_tap(mixed, weight, conv, prefill=prefill, own_history=True)
        if scratch is not None:
            if conv is not scratch:
                raise RuntimeError("Qwen3.5 convolution did not use its scratch")
            self.conv_scratch_calls = getattr(self, "conv_scratch_calls", 0) + 1
        self.native_conv_calls = getattr(self, "native_conv_calls", 0) + 1
        import torch_npu

        # L2(x, eps) = RMSNorm(x, gamma=1/sqrt(d), eps/d).
        d = self.head_k_dim
        gamma = x.new_full((d,), d**-0.5, dtype=torch.float32)
        qk, v = y.split([2 * key_dim, value_dim], dim=-1)
        qk, _ = torch_npu.npu_rms_norm(qk.contiguous().view(n, -1, d), gamma, _QK_L2_EPS / d)
        q, k = qk.chunk(2, dim=1)
        q, k = q.contiguous(), k.contiguous()
        v = v.contiguous().view(n, -1, d)
        if prefill:
            o, state = gdn_prefill(q, k, v, g, beta)
        elif self.delta_step is not None:
            assert self.delta_decode is not None
            o, state = self.delta_decode(
                q, k, v, g, beta, prior, self.parents, step=self.delta_step
            )
            self.delta_calls = getattr(self, "delta_calls", 0) + 1
        else:
            o, state = gdn_decode(q, k, v, g, beta, prior, self.parents)
        self.state = None if scratch is not None else (conv, state)
        self.parents = None
        f = self.norm.forward_native(o, z.view_as(o))
        return self.out_proj(f.reshape(n, -1))[0]


class AscendQwen35ForCausalLM(Qwen3_5ForCausalLM):
    """Keep the native Dense decoder, weight loader and tied embeddings."""

    def __init__(self, *, vllm_config, prefix=""):
        if vllm_config.parallel_config.tensor_parallel_size != 1:
            raise NotImplementedError("Qwen3.5 Beam requires a single NPU")
        if not supports_dense(
            vllm_config.model_config, get_beam_model_spec(vllm_config.model_config)
        ):
            raise NotImplementedError("Unsupported Qwen3.5 GDN or GQA geometry")
        config = vllm_config.model_config.hf_text_config
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        soc = torch.npu.get_soc_version()
        for module in self.modules():
            if isinstance(module, AscendBeamGemmaNorm):
                module.enable_beam(soc)

        self.gdn_layers = tuple(m for m in self.modules() if isinstance(m, AscendGDN))
        if len(self.gdn_layers) != config.layer_types.count("linear_attention"):
            raise RuntimeError("Qwen3.5 requires the Ascend GDN implementation")

        self.delta_decode = _select_delta_decode(config, vllm_config.model_config.dtype, soc)
        # Registration is process-wide. Activate only this model's flat GDN layers.
        for layer in self.gdn_layers:
            if layer.gqa_interleaved_layout:
                raise NotImplementedError("Qwen3.5 Beam requires flat GDN projections")
            layer.beam_enabled = True
            layer.graph_enabled = not vllm_config.model_config.enforce_eager
            layer.delta_decode = self.delta_decode

    def load_weights(self, weights):
        text = ((k, v) for k, v in weights if not k.startswith("model.visual."))
        return super().load_weights(text)

    def reorder_gdn_state(self, parent_indices, *, step: int, decode_steps: int):
        # Select one state representation for the whole eager request.
        incremental = self.delta_decode is not None and 1 <= decode_steps <= MAX_DELTA_DECODE_STEPS
        parents = parent_indices.reshape(-1).long()
        for layer in self.gdn_layers:
            layer.parents = parents
            if not layer.graph_enabled:
                layer.delta_step = step if incremental else None

    def clear_gdn_state(self):
        for layer in self.gdn_layers:
            layer.parents = layer.state = layer.delta_step = None
