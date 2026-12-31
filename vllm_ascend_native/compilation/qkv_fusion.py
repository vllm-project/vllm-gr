# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from contextlib import ExitStack, contextmanager

import torch
from vllm.utils.torch_utils import direct_register_custom_op


def _fused_qkv(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    q_size: int,
    kv_size: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Import the Ascend Triton backend only when the actual NPU op executes;
    # host/FakeTensor reflection does not initialize an accelerator.
    from ..ops.triton.qkv_kernel import fused_qkv_rmsnorm_rope

    return fused_qkv_rmsnorm_rope(
        qkv, q_weight, k_weight, cos_sin_cache, positions, q_size, kv_size, eps
    )


def _fused_qkv_fake(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    q_size: int,
    kv_size: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens = qkv.shape[0]
    return (
        qkv.new_empty((tokens, q_size)),
        qkv.new_empty((tokens, kv_size)),
        qkv.new_empty((tokens, kv_size)),
    )


direct_register_custom_op(
    op_name="gr_ascend_qkv_rmsnorm_rope",
    op_func=_fused_qkv,
    fake_impl=_fused_qkv_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


def _qwen3_forward(self, positions, hidden_states):
    qkv, _ = self.qkv_proj(hidden_states)
    q, k, v = torch.ops.vllm.gr_ascend_qkv_rmsnorm_rope.default(
        qkv,
        self.q_norm.weight,
        self.k_norm.weight,
        self.rotary_emb._match_cos_sin_cache_dtype(qkv),
        positions,
        self.q_size,
        self.kv_size,
        self.q_norm.variance_epsilon,
    )
    output, _ = self.o_proj(self.attn(q, k, v))
    return output


@contextmanager
def full_graph_qkv(runner):
    """Select the fused kernel for warmup and capture on this runner only."""
    from ..runtime.soc import supports_qkv_fusion

    if not supports_qkv_fusion(torch.npu.get_soc_version()):
        yield
        return

    from vllm.model_executor.models.qwen3 import Qwen3Attention
    from vllm.model_executor.models.qwen3_moe import Qwen3MoeAttention

    from ..ops.layers import AscendRotaryEmbedding

    # ACL replays the recorded kernels without calling Python. Restore the
    # original forward even if warmup or capture fails, keeping eager intact.
    with ExitStack() as stack:
        for layer in runner.get_model().modules():
            if type(layer) not in (Qwen3Attention, Qwen3MoeAttention) or "forward" in vars(layer):
                continue
            # Qwen3 omits both modules when qk_norm=False. MoE always has them.
            q_norm = getattr(layer, "q_norm", None)
            k_norm = getattr(layer, "k_norm", None)
            rope = layer.rotary_emb
            if (
                layer.head_dim != 128
                or not isinstance(rope, AscendRotaryEmbedding)
                or not rope.is_neox_style
                or rope.rotary_dim != 128
                or q_norm is None
                or k_norm is None
                or q_norm.variance_epsilon != k_norm.variance_epsilon
            ):
                continue
            layer.forward = _qwen3_forward.__get__(layer)
            stack.callback(delattr, layer, "forward")
        yield
