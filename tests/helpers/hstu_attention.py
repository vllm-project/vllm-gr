# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Small factories shared by the HSTU attention contract tests."""

from collections.abc import Sequence
from os import environ
from types import SimpleNamespace
from typing import Any

import torch

_HSTU_HEAD_SIZES = (32, 64, 128, 256)
_SM100_MAJOR = 10
_HSTU_DTYPE_DISABLED_FLAGS = {
    torch.float16: "HSTU_DISABLE_FP16",
    torch.bfloat16: "HSTU_DISABLE_BF16",
}


def _declared_hstu_built_head_sizes(
    capability: tuple[int, int] | None = None,
) -> frozenset[int] | None:
    """Read the head-size specializations declared by the installed HSTU build.

    HSTU_DISABLE_HDIM* only describes the AOT C++ kernels. The SM100 path
    compiles its own kernels at runtime, so ignore those flags there. An
    explicit HSTU_BUILT_HEAD_SIZES override still takes precedence.
    """
    declared = environ.get("HSTU_BUILT_HEAD_SIZES")
    if declared is not None:
        parsed = frozenset(int(size) for size in declared.split(",") if size.strip())
        if parsed:
            return parsed
    if capability is not None and capability[0] == _SM100_MAJOR:
        return None
    if any(f"HSTU_DISABLE_HDIM{size}" in environ for size in _HSTU_HEAD_SIZES):
        # FBGEMM setup.py compares exactly against "TRUE".
        enabled = frozenset(
            size
            for size in _HSTU_HEAD_SIZES
            if environ.get(f"HSTU_DISABLE_HDIM{size}", "FALSE") != "TRUE"
        )
        return enabled
    return None


def _hstu_build_skip_reason(head_size: int, built_head_sizes: frozenset[int] | None) -> str | None:
    """Return a skip reason when the available build set excludes the size."""
    if built_head_sizes is None or head_size in built_head_sizes:
        return None
    return (
        f"head_size={head_size} is not compiled into this HSTU build "
        f"(available: {sorted(built_head_sizes)})"
    )


def _hstu_dtype_skip_reason(dtype: torch.dtype, capability: tuple[int, int] | None) -> str | None:
    """Return a skip reason when the C++ HSTU build explicitly excludes a dtype."""
    if capability is not None and capability[0] == _SM100_MAJOR:
        return None
    flag = _HSTU_DTYPE_DISABLED_FLAGS.get(dtype)
    if flag is None or environ.get(flag) != "TRUE":
        return None
    return f"dtype {dtype} is disabled in this HSTU build ({flag}=TRUE)"


_HSTU_FP16_DISABLED_ERROR = "This hstu attention build does not support fp16."


def _hstu_dtype_runtime_skip_reason(
    dtype: torch.dtype, capability: tuple[int, int] | None, error: RuntimeError
) -> str | None:
    """Allow an undeclared C++ FP16-disabled build to skip its rejection."""
    if dtype != torch.float16:
        return None
    if capability is not None and capability[0] == _SM100_MAJOR:
        return None
    if "HSTU_DISABLE_FP16" in environ:
        return None
    if str(error) != _HSTU_FP16_DISABLED_ERROR:
        return None
    return str(error)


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
