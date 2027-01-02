# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Single-prompt native attention for 256-wide Qwen3.5 heads."""

GQA_HEAD_DIM = 256


def full_attention(layer, query, key, value, kv_cache, metadata, scale):
    from ..attention import BeamDecodeMetadata

    if isinstance(metadata, BeamDecodeMetadata):
        raise ValueError("Qwen3.5 Prefill supports only one generated token")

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
    return result
