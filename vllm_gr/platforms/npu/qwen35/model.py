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


class _PrefillZ:
    """Keep the projection stream and its output alive across graph capture."""

    def __init__(self, stream: torch.npu.SyncLaunchStream | None) -> None:
        # Both branches join the main stream before the next layer starts.
        self.stream = stream if stream is not None else torch.npu.SyncLaunchStream()
        self.buffer: torch.Tensor | None = None

    def output(self, x: torch.Tensor, width: int) -> torch.Tensor:
        # Profiling may use a larger shape. Only one exact Prefill bucket is
        # admitted, so its warmup replaces the profiling buffer before capture.
        shape = (x.size(0), width)
        z = self.buffer
        if z is None or z.shape != shape or z.device != x.device or z.dtype != x.dtype:
            self.buffer = z = x.new_empty(shape)
        return z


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
    direct_prefill = False
    delta_step: int | None = None
    delta_decode: Callable[..., tuple[torch.Tensor, GDNDelta]] | None = None
    prefill_z: _PrefillZ | None = None
    state: tuple[torch.Tensor, torch.Tensor | GDNDelta] | None = None
    parents: torch.Tensor | None = None
    terminal_conv_scratch: torch.Tensor | None = None
    conv_prompt: torch.Tensor | None = None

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
        graph_enabled = self.direct_prefill
        direct = (
            graph_enabled
            and prefill
            and self.quant_config is None
            and x.dtype == torch.bfloat16
            and self.in_proj_qkvz.bias is None
            and self.in_proj_qkvz.weight.shape == (conv_dim + value_dim, x.shape[1])
            and self.in_proj_qkvz.weight.dtype == x.dtype
        )
        projection = getattr(self, "prefill_z", None) if direct else None
        if direct:
            self.layout_calls = getattr(self, "layout_calls", 0) + 1
            # Split the flat [Q,K,V,Z] weights by row so both projections are contiguous.
            w_qkv, w_z = self.in_proj_qkvz.weight.split([conv_dim, value_dim], dim=0)
            mixed = F.linear(x, w_qkv)
            if projection is None:
                z = F.linear(x, w_z)
        else:
            packed, _ = self.in_proj_qkvz(x)
            mixed, z = packed.split([conv_dim, value_dim], dim=-1)
        b, a = self.in_proj_ba(x)[0].chunk(2, dim=-1)
        if projection is not None:
            z = projection.output(x, value_dim)
            self.z_input_ready.record(torch.npu.current_stream())
            with torch.npu.stream(projection.stream):
                self.z_input_ready.wait(projection.stream)
                torch.mm(x, w_z.t(), out=z)
                self.z_output_ready.record(projection.stream)
            self.z_overlap_calls = getattr(self, "z_overlap_calls", 0) + 1
        # Compute the gates after convolution on incremental Decode.
        defer_gates = (
            graph_enabled and not prefill and self.delta_step is not None and x.device.type == "npu"
        )
        if not defer_gates:
            g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias.float())
            beta = b.float().sigmoid().to(x.dtype)
        value_plane = None
        scratch = getattr(self, "terminal_conv_scratch", None)
        prompt = getattr(self, "conv_prompt", None)
        if prompt is not None and (not defer_gates or scratch is not None):
            raise RuntimeError("Invalid compact Qwen3.5 convolution binding")
        if prefill:
            conv = x.new_zeros((1, 3, conv_dim))
        else:
            if self.state is None:
                raise RuntimeError("GDN decode requires a live prompt state")
            if prompt is not None:
                from .conv_pack import direct_conv

                planes, mixed = direct_conv(
                    mixed,
                    prompt,
                    self.state[0],
                    self.parents,
                    self.conv1d.weight.reshape(conv_dim, 4),
                    self.delta_step,
                )
                y = planes[: n * 2 * key_dim].view(n, 2 * key_dim)
                value_plane = planes[n * 2 * key_dim :].view(n, value_dim)
                self.direct_conv_calls = getattr(self, "direct_conv_calls", 0) + 1
            elif scratch is None:
                conv = self.state[0].index_select(0, self.parents)
            else:
                if (
                    not graph_enabled
                    or self.delta_step != MAX_DELTA_DECODE_STEPS - 1
                    or scratch.shape != (n, 3, conv_dim)
                ):
                    raise RuntimeError("Invalid terminal Qwen3.5 convolution scratch")
                # Every child owns a separate row. The next layer overwrites all
                # rows on this stream only after this layer's CANN update.
                torch.index_select(self.state[0], 0, self.parents, out=scratch)
                conv = scratch
            prior = self.state[1]
        if prompt is None:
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
        if defer_gates:
            g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias.float())
            beta = b.float().sigmoid().to(x.dtype)
        gamma = x.new_full((d,), d**-0.5, dtype=torch.float32)
        if direct:
            # Separate norms produce contiguous TND inputs without another QK copy.
            q, k, v = y.split([key_dim, key_dim, value_dim], dim=-1)
            q, _ = torch_npu.npu_rms_norm(q.contiguous().view(n, -1, d), gamma, _QK_L2_EPS / d)
            k, _ = torch_npu.npu_rms_norm(k.contiguous().view(n, -1, d), gamma, _QK_L2_EPS / d)
        else:
            if value_plane is None:
                qk, v = y.split([2 * key_dim, value_dim], dim=-1)
            else:
                qk, v = y, value_plane
            qk, _ = torch_npu.npu_rms_norm(qk.contiguous().view(n, -1, d), gamma, _QK_L2_EPS / d)
            q, k = qk.chunk(2, dim=1)
            if not graph_enabled or self.delta_step is None:
                q, k = q.contiguous(), k.contiguous()
        # Only captured incremental Decode retains a view of normalized QK.
        # Its graph pool is profiled with this storage. Preserve eager KV budgeting.
        if not graph_enabled or prefill or self.delta_step is None:
            v = v.contiguous()
        v = v.view(n, -1, d)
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
        if prompt is not None:
            self.state = (mixed, state) if self.delta_step == 0 else None
        else:
            self.state = None if scratch is not None else (conv, state)
        self.parents = None
        if projection is not None:
            self.z_output_ready.wait(torch.npu.current_stream())
        if o.device.type == "npu":
            from ..ops.gated_norm import gated_norm

            f = gated_norm(self.norm, o, z.view_as(o))
        else:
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
        overlap_z = not vllm_config.model_config.enforce_eager and self.delta_decode is not None
        projection = _PrefillZ(None) if overlap_z else None
        # Registration is process-wide. Activate only this model's flat GDN layers.
        for layer in self.gdn_layers:
            if layer.gqa_interleaved_layout:
                raise NotImplementedError("Qwen3.5 Beam requires flat GDN projections")
            layer.beam_enabled = True
            layer.direct_prefill = not vllm_config.model_config.enforce_eager
            layer.delta_decode = self.delta_decode
            if projection is not None:
                layer.prefill_z = projection
                layer.z_input_ready = torch.npu.Event()
                layer.z_output_ready = torch.npu.Event()

    def load_weights(self, weights):
        text = ((k, v) for k, v in weights if not k.startswith("model.visual."))
        return super().load_weights(text)

    def reorder_gdn_state(self, parent_indices, *, step: int, decode_steps: int):
        # Select one state representation for the whole eager request.
        # Graphs bind the step only during capture.
        incremental = self.delta_decode is not None and 1 <= decode_steps <= MAX_DELTA_DECODE_STEPS
        parents = parent_indices.reshape(-1).long()
        for layer in self.gdn_layers:
            layer.parents = parents
            if not layer.direct_prefill:
                layer.delta_step = step if incremental else None

    def clear_gdn_state(self):
        for layer in self.gdn_layers:
            layer.parents = layer.state = layer.delta_step = None
