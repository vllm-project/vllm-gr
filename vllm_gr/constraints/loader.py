# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Construct independent CPU/CUDA/platform Backends from a canonical Artifact."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from numpy.typing import NDArray

from vllm_gr.config.models import (
    MAX_CONSTRAINT_CANDIDATE_WIDTH,
    TRIE_TABLE_FORMAT,
    ConstraintBackendKind,
    ConstraintTableSpec,
)
from vllm_gr.constraints import readiness as constraint_readiness
from vllm_gr.constraints.artifact import (
    load_constraint_table_artifact,
    load_trie_artifact,
)
from vllm_gr.constraints.backend import (
    BackendState,
    Capabilities,
    ConstraintBackend,
    ConstraintBackendInfo,
)
from vllm_gr.constraints.cpu_backend import CPUConstraintBackend
from vllm_gr.constraints.layout.trie import TrieLayout
from vllm_gr.constraints.readiness import ReadinessCase, readiness_cases
from vllm_gr.constraints.table import (
    CONSTRAINT_TABLE_TENSOR_NAMES,
    ConstraintTable,
    token_id_window,
)

if TYPE_CHECKING:
    from vllm_gr.constraints.cuda_backend import CUDAConstraintBackend

_LOGIT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _validate_loader_inputs(
    *,
    device: torch.device,
    vocab_size: int,
    dtype: torch.dtype,
    max_rows: int,
) -> None:
    if not isinstance(device, torch.device):
        raise ValueError(f"constraint device must be torch.device, got {device!r}")
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size <= 0:
        raise ValueError(f"constraint vocab_size must be positive, got {vocab_size!r}")
    if dtype not in _LOGIT_DTYPES:
        raise ValueError(f"constraint dtype must be fp16/bf16/fp32, got {dtype}")
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows <= 0:
        raise ValueError(f"constraint max_rows must be positive, got {max_rows!r}")


def _backend_info(
    table: ConstraintTable,
    *,
    backend: ConstraintBackendKind,
    max_top_k: int,
    max_rows: int,
    host_memory_bytes: int,
    device_memory_bytes: int,
    capabilities: Capabilities = Capabilities(),
) -> ConstraintBackendInfo:
    return ConstraintBackendInfo(
        table_metadata=table.metadata,
        backend=backend,
        max_top_k=max_top_k,
        max_rows=max_rows,
        host_memory_bytes=host_memory_bytes,
        device_memory_bytes=device_memory_bytes,
        capabilities=capabilities,
    )


def _max_top_k(config: ConstraintTableSpec) -> int:
    max_top_k = config.max_top_k
    assert max_top_k is not None
    return max_top_k


def _load_table(config: ConstraintTableSpec, *, vocab_size: int) -> ConstraintTable:
    assert config.path is not None
    assert config.artifact_digest is not None
    assert config.tokenizer_digest is not None
    return load_constraint_table_artifact(
        config.path,
        expected_digest=config.artifact_digest,
        expected_tokenizer_digest=config.tokenizer_digest,
        expected_vocab_size=vocab_size,
        expected_format=config.format,
    )


def _upload_table_tensor(array: NDArray[Any], device: torch.device) -> torch.Tensor:
    # Canonical arrays are permanently read-only. Use a writable staging copy
    # so torch.from_numpy never observes a non-writable buffer.
    staging = np.array(array, copy=True)
    try:
        return torch.from_numpy(staging).to(device=device)
    finally:
        del staging


def _unique_storage_bytes(tensors: dict[str, torch.Tensor]) -> int:
    """Count each owned storage once, independent of allocator state."""

    seen: set[tuple[str, int, int]] = set()
    total = 0
    for tensor in tensors.values():
        storage = tensor.untyped_storage()
        size = int(storage.nbytes())
        key = (str(tensor.device), int(storage.data_ptr()), size)
        if key not in seen:
            seen.add(key)
            total += size
    return total


def _upload_cuda_backend(
    table: ConstraintTable,
    *,
    device: torch.device,
    max_top_k: int,
    max_rows: int,
) -> tuple[CUDAConstraintBackend, tuple[ReadinessCase, ...]]:
    from vllm_gr.constraints.cuda_backend import CUDAConstraintBackend
    from vllm_gr.ops.cuda.rec_constrained_topk import validate_cuda_sort_capacity

    validate_cuda_sort_capacity(
        table.max_first_degree,
        table.metadata.max_prefix1_degree,
        table.metadata.max_prefix2_degree,
    )
    cases = tuple(
        case
        for trie_id in range(table.metadata.trie_count)
        for case in readiness_cases(table, max_top_k, trie_id)
    )
    device_tables: dict[str, torch.Tensor] = {}
    backend: CUDAConstraintBackend | None = None
    try:
        for name in CONSTRAINT_TABLE_TENSOR_NAMES:
            device_tables[name] = _upload_table_tensor(getattr(table, name), device)
        if table.metadata.trie_count > 1:
            device_tables["first_token_offsets"] = _upload_table_tensor(table.root_offsets, device)
        constraint_readiness.synchronize(device)
        window = token_id_window(table.first_token_ids, table.prefix1_values, table.prefix2_values)
        info = _backend_info(
            table,
            backend=ConstraintBackendKind.CUDA,
            max_top_k=max_top_k,
            max_rows=max_rows,
            host_memory_bytes=0,
            device_memory_bytes=_unique_storage_bytes(device_tables),
            capabilities=Capabilities(
                fixed_output=True,
                sliced_logits=window != (0, table.metadata.vocab_size),
                kernel_valid_mask=True,
            ),
        )
        backend = CUDAConstraintBackend(
            first_token_ids=device_tables["first_token_ids"],
            prefix1_offsets=device_tables["prefix1_offsets"],
            prefix1_values=device_tables["prefix1_values"],
            prefix1_pair_keys=device_tables["prefix1_pair_keys"],
            prefix2_value_offsets=device_tables["prefix2_value_offsets"],
            prefix2_values=device_tables["prefix2_values"],
            info=info,
            vocab_slice=window,
            first_token_offsets=device_tables.get("first_token_offsets"),
            max_first_degree=table.max_first_degree,
        )
        return backend, cases
    except BaseException:
        if backend is not None:
            backend.close()
        device_tables.clear()
        raise


def _load_cpu_backend(
    config: ConstraintTableSpec,
    *,
    device: torch.device,
    vocab_size: int,
    dtype: torch.dtype,
    max_rows: int,
) -> ConstraintBackend:
    del device, dtype
    table = _load_table(config, vocab_size=vocab_size)
    info = _backend_info(
        table,
        backend=ConstraintBackendKind.CPU,
        max_top_k=_max_top_k(config),
        max_rows=max_rows,
        host_memory_bytes=table.total_bytes,
        device_memory_bytes=0,
    )
    return CPUConstraintBackend(table, info)


def _load_cuda_backend(
    config: ConstraintTableSpec,
    *,
    device: torch.device,
    vocab_size: int,
    dtype: torch.dtype,
    max_rows: int,
) -> ConstraintBackend:
    max_top_k = _max_top_k(config)
    if max_top_k > MAX_CONSTRAINT_CANDIDATE_WIDTH:
        raise ValueError(
            f"CUDA constraint max_top_k must be <= {MAX_CONSTRAINT_CANDIDATE_WIDTH}, "
            f"got {max_top_k}"
        )
    if dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"CUDA constraint logits must be fp16/bf16, got {dtype}")
    if device.type != "cuda":
        raise RuntimeError(f"CUDA constraint backend requires a CUDA device, got {device}")
    table = _load_table(config, vocab_size=vocab_size)
    backend, cases = _upload_cuda_backend(
        table,
        device=device,
        max_top_k=max_top_k,
        max_rows=max_rows,
    )
    del table
    try:
        backend.verify(
            cases=cases,
            device=device,
            dtype=dtype,
            max_rows=max_rows,
        )
        backend.mark_ready()
        return backend
    except BaseException:
        backend.close()
        raise


def _load_platform_backend(
    config: ConstraintTableSpec,
    *,
    device: torch.device,
    vocab_size: int,
    dtype: torch.dtype,
    max_rows: int,
) -> ConstraintBackend:
    from vllm_gr.platforms import get_current_gr_platform

    platform = get_current_gr_platform()
    max_top_k = _max_top_k(config)
    platform.validate_constraint_backend(
        device=device, dtype=dtype, max_rows=max_rows, max_top_k=max_top_k
    )
    table: ConstraintTable | TrieLayout
    if config.format == TRIE_TABLE_FORMAT:
        if platform.backend_id != "ascend":
            raise ValueError("Trie layout requires native Ascend")
        table = load_trie_artifact(config, vocab_size)
    else:
        table = _load_table(config, vocab_size=vocab_size)
    platform_backend = platform.create_constraint_backend(
        table, device=device, dtype=dtype, max_rows=max_rows, max_top_k=max_top_k
    )
    metadata = table.metadata
    del table
    # Only native Tries use staged upload. Other platform factories return READY.
    try:
        if config.format == TRIE_TABLE_FORMAT:
            platform_backend.verify()
        info = platform_backend.info
        if (
            info.backend is not ConstraintBackendKind.PLATFORM
            or info.table_metadata != metadata
            or info.max_rows < max_rows
            or info.max_top_k < max_top_k
            or platform_backend.state is not BackendState.READY
        ):
            raise ValueError(
                f"GR platform {platform.backend_id!r} returned incompatible constraint metadata"
            )
    except BaseException:
        platform_backend.close()
        raise
    return platform_backend


_Factories = Callable[..., ConstraintBackend]

_FACTORIES: dict[ConstraintBackendKind, _Factories] = {
    ConstraintBackendKind.CPU: _load_cpu_backend,
    ConstraintBackendKind.CUDA: _load_cuda_backend,
    ConstraintBackendKind.PLATFORM: _load_platform_backend,
}


def load_constraint_backend(
    config: ConstraintTableSpec,
    *,
    device: torch.device,
    vocab_size: int,
    dtype: torch.dtype,
    max_rows: int,
) -> ConstraintBackend | None:
    """Load exactly one independent Backend, or return ``None`` when disabled."""

    if not config.enabled:
        return None
    backend_kind = config.backend
    if backend_kind is ConstraintBackendKind.AUTO:
        from vllm_gr.platforms import get_current_gr_platform

        backend_kind = ConstraintBackendKind(get_current_gr_platform().canonical_constraint_backend)
    _validate_loader_inputs(
        device=device,
        vocab_size=vocab_size,
        dtype=dtype,
        max_rows=max_rows,
    )
    if config.path is None or config.artifact_digest is None or config.tokenizer_digest is None:
        raise ValueError("enabled constraint table configuration is incomplete")
    if config.format == TRIE_TABLE_FORMAT and backend_kind is not ConstraintBackendKind.PLATFORM:
        raise ValueError("Trie layout requires native Ascend")
    factory = _FACTORIES.get(backend_kind)
    if factory is None:
        raise RuntimeError(f"unsupported constraint table backend {backend_kind!r}")
    return factory(
        config,
        device=device,
        vocab_size=vocab_size,
        dtype=dtype,
        max_rows=max_rows,
    )


__all__ = ["load_constraint_backend"]
