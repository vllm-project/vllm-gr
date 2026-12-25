# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Small factories shared by the HSTU attention contract tests."""

from types import SimpleNamespace

import torch


def make_hstu_impl(impl_cls, *, num_heads=4, num_kv_heads=4, head_size=128, **overrides):
    """Build an HSTU attention impl with the common valid test arguments."""
    args = {
        "num_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "head_size": head_size,
        "scale": head_size**-0.5,
        "alibi_slopes": None,
        "sliding_window": None,
        "kv_cache_dtype": "auto",
    }
    args.update(overrides)
    return impl_cls(**args)


def make_attached_metadata(lengths, target_counts, *, context_len=1, device="cpu"):
    """Build HSTU metadata and attach it to a simple attention metadata object."""
    from vllm_gr.v1.attention.backends import hstu_attn

    state = hstu_attn.build_hstu_attention_metadata(
        lengths,
        target_counts,
        context_len=context_len,
        device=torch.device(device),
    )
    metadata = SimpleNamespace()
    hstu_attn.attach_hstu_attention_metadata(metadata, state)
    return state, metadata
