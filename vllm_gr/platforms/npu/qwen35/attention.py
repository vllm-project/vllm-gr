# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Single-prompt native attention for 256-wide Qwen3.5 heads."""

import torch

DECODE_MODE = "fia"


def full_attention(layer, query, key, value, kv_cache, metadata, scale):
    from ..attention import BeamDecodeMetadata

    if isinstance(metadata, BeamDecodeMetadata):
        return beam_decode(query, key, value, kv_cache, metadata, layer.layer_name, scale)

    import torch_npu

    n, length = query.size(0), key.size(0)
    if n != length and not (
        0 < n < length
        and n == kv_cache.shape[2]
        and getattr(metadata, "tail_layer", None) == layer.layer_name
    ):
        raise ValueError("Unexpected Qwen3.5 query suffix")
    if metadata is None or metadata.seq_lens != (length,) or value.size(0) != length:
        raise ValueError("Qwen3.5 requires a single complete prompt")
    if metadata.block_table is not None:
        if metadata.slot_mapping is None:
            raise ValueError("Missing Qwen3.5 prompt slots")
        slots = metadata.slot_mapping.long()
        for cache, tensor in zip(kv_cache.unbind(0), (key, value), strict=True):
            cache.flatten(0, 1).index_copy_(0, slots, tensor.contiguous())
    result = torch_npu.npu_fused_infer_attention_score_v2(
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
        actual_seq_qlen=[n],
        # Right-down causal alignment keeps the suffix at its original positions.
        actual_seq_kvlen=[length],
        atten_mask=metadata.causal_mask.bool(),
        sparse_mode=3,
        input_layout="TND",
        num_query_heads=query.shape[1],
        num_key_value_heads=key.shape[1],
        softmax_scale=scale,
    )[0]
    metadata.native_fia_calls = getattr(metadata, "native_fia_calls", 0) + 1
    return result


def beam_decode(query, key, value, cache, metadata, name, scale):
    """Use one FIA call for a shared prompt and a private suffix per beam."""
    import torch_npu

    width, heads, dim = query.shape
    kv_heads = key.shape[1]
    step = metadata.decode_step
    suffix = metadata.suffix_caches[name]
    if (
        metadata.block_table.size(0) != 1
        or suffix[0].shape[:2] != (1, width)
        or heads % kv_heads
        or not 0 <= step < suffix[0].shape[3]
    ):
        raise ValueError("Invalid Qwen3.5 decode geometry")
    length = getattr(metadata, "fixed_prefix", None)
    if length is None:
        length = int(metadata.prefix_lens[0].item())
    pages = (length + cache.shape[2] - 1) // cache.shape[2]
    if pages > metadata.block_table.shape[1]:
        raise ValueError("Truncated Qwen3.5 prefix table")
    blocks = metadata.block_table[0, :pages].long()
    history = step + 1
    # The block table and the KV data change on each replay. Only the mask is static.
    # Flatten [beam, history] in that order, with one common prefix at the front.
    all_kv = []
    for pages_kv, bank, current in zip(cache.unbind(0), suffix, (key, value), strict=True):
        bank[0, :, :, step].copy_(current)
        prompt = pages_kv.index_select(0, blocks).flatten(0, 1)[:length]
        private = bank[0, :, :, :history].transpose(1, 2).reshape(width * history, kv_heads, dim)
        all_kv.append(torch.cat((prompt, private), 0).unsqueeze(0))

    # True means masked for FIA. One full mask per decode step is shared by all GQA layers.
    mask = getattr(metadata, "fia_beam_mask", None)
    if mask is None:
        beam = torch.arange(width, device=query.device, dtype=torch.int32)
        other = beam[:, None] != beam[None, :]
        other = other[:, :, None].expand(width, width, history).reshape(width, width * history)
        mask = torch.zeros(
            (1, 1, width, length + width * history), device=query.device, dtype=torch.bool
        )
        mask[0, 0, :, length:].copy_(other)
        metadata.fia_beam_mask = mask
    elif mask.shape != (1, 1, width, length + width * history):
        raise ValueError("Stale beam mask geometry")

    result, _ = torch_npu.npu_fused_infer_attention_score_v2(
        query.contiguous().unsqueeze(0),
        all_kv[0],
        all_kv[1],
        input_layout="BSND",
        num_query_heads=heads,
        num_key_value_heads=kv_heads,
        softmax_scale=scale,
        atten_mask=mask,
        sparse_mode=1,
    )
    metadata.native_fia_calls = getattr(metadata, "native_fia_calls", 0) + 1
    return result.squeeze(0)


class PrefillTailLayer(torch.nn.Module):
    """Capture only the final queries while filling every prompt KV slot."""

    @staticmethod
    def supports(layer) -> bool:
        return (
            layer.layer_type == "full_attention"
            and not layer.layer_scale
            and not layer.use_attn_reduce_scatter_for_moe
            and layer.self_attn.attn_output_gate
            and layer.self_attn.qkv_proj.bias is None
        )

    def __init__(self, layer, tail):
        super().__init__()
        if not self.supports(layer):
            raise ValueError("Unsupported Qwen3.5 tail layer")
        self.layer = layer
        self.tail = tail

    def forward(self, hidden_states, residual, positions):
        from torch.nn.functional import linear

        layer, tail = self.layer, self.tail
        attn = layer.self_attn
        x, residual = layer.input_layernorm(hidden_states, residual)
        qg_weight, kv_weight = attn.qkv_proj.weight.split((2 * attn.q_size, 2 * attn.kv_size))
        qg = linear(x[-tail:], qg_weight).view(tail, attn.num_heads, 2 * attn.head_dim)
        q, gate = qg.chunk(2, dim=-1)
        k, v = linear(x, kv_weight).chunk(2, dim=-1)
        q = attn.q_norm(q)
        k = attn.k_norm(k.view(-1, attn.num_kv_heads, attn.head_dim))

        # Match the vLLM M-RoPE text path for unequal Q and KV lengths.
        rope = attn.rotary_emb
        cos, sin = rope._match_cos_sin_cache_dtype(q)[positions].chunk(2, dim=-1)

        def rotate(t):
            rotary = rope.apply_rotary_emb.forward_native(
                t[..., : rope.rotary_dim], cos[-t.size(0) :], sin[-t.size(0) :]
            )
            return torch.cat((rotary, t[..., rope.rotary_dim :]), dim=-1).flatten(1)

        out = attn.attn(rotate(q), rotate(k), v)
        out = attn.o_proj(out * torch.sigmoid(gate.flatten(1)))[0]
        x, residual = layer.post_attention_layernorm(out, residual[-tail:])
        return layer.mlp(x), residual
