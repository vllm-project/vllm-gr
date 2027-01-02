# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Single-prompt native attention for 256-wide Qwen3.5 heads."""

import torch

GQA_HEAD_DIM = 256
DECODE_MODE = "fia"


def can_pack_gqa_cache(cache: torch.Tensor, *, profiling: bool) -> bool:
    # Scratch pages cannot predict the final K/V offsets. Reserve the gather
    # and concatenation buffers until the persistent cache size is known.
    return not profiling and cache.numel() // 2 <= torch.iinfo(torch.int32).max


def full_attention(layer, query, key, value, kv_cache, metadata, scale):
    from ..attention import BeamDecodeMetadata

    if isinstance(metadata, BeamDecodeMetadata):
        return beam_decode(query, key, value, kv_cache, metadata, layer.layer_name, scale)

    import torch_npu

    n, length = query.size(0), key.size(0)
    if n != length:
        raise ValueError("Qwen3.5 Prefill requires the complete query sequence")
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
    length = metadata.fixed_prefix
    if length is None or length <= 0:
        raise ValueError("Qwen3.5 Decode requires a positive host prefix length")
    pages = (length + cache.shape[2] - 1) // cache.shape[2]
    if pages > metadata.block_table.shape[1]:
        raise ValueError("Truncated Qwen3.5 prefix table")
    history = step + 1
    all_kv = None
    if key.device.type == "npu":
        from .gqa_pack import pack_gqa_kv

        all_kv = pack_gqa_kv(
            cache,
            metadata.block_table,
            suffix,
            key,
            value,
            length,
            step,
            profiling=metadata.kv_cache_profiling,
        )
    if all_kv is None:
        blocks = metadata.block_table[0, :pages].long()
        # The block table and the KV data change on each replay. Only the mask is static.
        # Flatten [beam, history] in that order, with one common prefix at the front.
        all_kv = []
        for pages_kv, bank, current in zip(cache.unbind(0), suffix, (key, value), strict=True):
            bank[0, :, :, step].copy_(current)
            prompt = pages_kv.index_select(0, blocks).flatten(0, 1)[:length]
            private = bank[0, :, :, :history].transpose(1, 2)
            private = private.reshape(width * history, kv_heads, dim)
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
