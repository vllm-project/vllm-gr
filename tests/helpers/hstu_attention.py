# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Small factories shared by the HSTU attention contract tests."""

from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import torch


def make_hstu_impl(
    impl_cls: type[Any],
    *,
    num_heads: int = 4,
    num_kv_heads: int = 4,
    head_size: int = 128,
    **overrides: Any,
) -> Any:
    """Build an HSTU attention impl with the common valid test arguments."""
    args: dict[str, Any] = {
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


def make_attached_metadata(
    lengths: Sequence[int],
    target_counts: Sequence[int],
    *,
    context_len: int = 1,
    device: str | torch.device = "cpu",
) -> tuple[Any, SimpleNamespace]:
    """Build HSTU metadata and attach it to a simple attention metadata object."""
    from vllm_gr.v1.attention.backends import hstu_attn

    state = hstu_attn.build_hstu_attention_metadata(
        lengths,
        target_counts,
        context_len=context_len,
        device=torch.device(device),
    )
    metadata = SimpleNamespace(query_start_loc=state.query_start_loc.clone())
    hstu_attn.attach_hstu_attention_metadata(metadata, state)
    return state, metadata
