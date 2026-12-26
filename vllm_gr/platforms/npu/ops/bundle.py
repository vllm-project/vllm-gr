# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Ascend NPU operator bundle with CPU-safe probing and lazy vendor imports."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from importlib import import_module
from typing import TYPE_CHECKING, Any

from vllm_gr.ops.contracts import (
    BackendCapabilities,
    OpsProbeReport,
)

if TYPE_CHECKING:
    import torch

    from vllm_gr.constraints.backend import ConstraintOutput

NPU_CAPABILITIES = BackendCapabilities(
    supports_beam_attn=False,
    supports_beam_step=True,
    supports_constrained_topk=True,
    supports_unconstrained_topk=True,
    supports_graph_capture=True,
    supports_stream_core_limits=True,
    kv_layouts=("paged_shared+contiguous_unshared", "nz_or_nd"),
)


_BEAM_STEP_REQUIRED_OPS = (
    "cache_unshared_kv",
    "select_unshared_kv",
    "beam_search_group",
    "beam_search_rec_final_select",
)


def probe() -> OpsProbeReport:
    """Probe Ascend NPU runtime, Triton-Ascend, xLLM ops, and stream limits safely."""
    details: dict[str, str] = {}
    errors: list[str] = []

    torch_npu_mod: Any = None
    torch_npu_imported = False
    npu_available = False
    try:
        torch_npu_mod = import_module("torch_npu")
        torch_npu_imported = True
        npu_ns = getattr(torch_npu_mod, "npu", None)
        is_avail = getattr(npu_ns, "is_available", None)
        if bool(callable(is_avail) and is_avail()):
            device_count_fn = getattr(npu_ns, "device_count", None)
            count = int(device_count_fn()) if callable(device_count_fn) else 1
            if count > 0:
                npu_available = True
                details["torch_npu"] = f"available (devices={count})"
            else:
                details["torch_npu"] = f"imported (devices={count})"
                errors.append(f"torch_npu.npu.device_count() returned {count}")
        else:
            details["torch_npu"] = "imported (device unavailable)"
            errors.append("torch_npu.npu.is_available() is False")
    except Exception as exc:
        npu_available = False
        details["torch_npu"] = "unavailable"
        errors.append(f"torch_npu unavailable: {exc}")

    triton_ascend_available = False
    try:
        import_module("triton._C.libtriton.ascend")
        triton_ascend_available = True
        details["triton_ascend"] = "available"
    except Exception as exc:
        details["triton_ascend"] = "unavailable"
        errors.append(f"triton._C.libtriton.ascend unavailable: {exc}")

    beam_ops_available = False
    rec_topk_available = False
    try:
        xllm_mod = import_module("vllm_gr.platforms.npu.ops.xllm")
        has_op_fn = getattr(xllm_mod, "has_op", None)
        if not callable(has_op_fn):
            details["beam_ops"] = "unavailable (missing xllm has_op)"
            details["rec_constrained_topk"] = "unavailable (missing xllm has_op)"
        else:
            missing_ops = [op for op in _BEAM_STEP_REQUIRED_OPS if not bool(has_op_fn(op))]
            if not missing_ops:
                beam_ops_available = True
                details["beam_ops"] = "available"
            else:
                details["beam_ops"] = f"unavailable (missing ops: {', '.join(missing_ops)})"

            rec_topk_available = bool(has_op_fn("rec_constrained_topk"))
            details["rec_constrained_topk"] = (
                "available" if rec_topk_available else "unavailable (missing rec_constrained_topk)"
            )
    except Exception as exc:
        details["beam_ops"] = f"unavailable ({type(exc).__name__})"
        details["rec_constrained_topk"] = f"unavailable ({type(exc).__name__})"

    candidate_topk_available = False
    try:
        candidate_topk_mod = import_module("vllm_gr.platforms.npu.ops.candidate_topk")
        candidate_topk_available = callable(
            getattr(candidate_topk_mod, "select_npu_candidates", None)
        )
        details["candidate_topk"] = "available" if candidate_topk_available else "unavailable"
    except Exception as exc:
        details["candidate_topk"] = f"unavailable ({type(exc).__name__})"

    beam_attn_available = NpuBeamAttnOps().is_available()
    details["beam_attn"] = (
        "available" if beam_attn_available else "unavailable (standalone adapter not yet ready)"
    )

    stream_limit_available = False
    if torch_npu_imported and torch_npu_mod is not None:
        npu_ns = getattr(torch_npu_mod, "npu", None)
        stream_limit_fn = getattr(npu_ns, "set_stream_limit", None)
        if not callable(stream_limit_fn):
            try:
                torch_mod = import_module("torch")
                stream_limit_fn = getattr(getattr(torch_mod, "npu", None), "set_stream_limit", None)
            except Exception:
                stream_limit_fn = None
        stream_limit_available = callable(stream_limit_fn)
    details["stream_core_limits"] = "available" if stream_limit_available else "unavailable"

    available = torch_npu_imported and npu_available and triton_ascend_available
    capabilities = BackendCapabilities(
        supports_beam_attn=available and beam_attn_available,
        supports_beam_step=available and beam_ops_available,
        supports_constrained_topk=available and rec_topk_available,
        supports_unconstrained_topk=available and candidate_topk_available,
        supports_graph_capture=available,
        supports_stream_core_limits=stream_limit_available,
        kv_layouts=NPU_CAPABILITIES.kv_layouts,
    )
    return OpsProbeReport(
        backend_id="ascend",
        available=available,
        capabilities=capabilities,
        details=details,
        errors=tuple(errors),
    )


def _step_tensor(decode_step: int | torch.Tensor, device: torch.device) -> torch.Tensor:
    """Build the int32 ``[1]`` step tensor required by xLLM cache/attention ops."""
    import torch

    if isinstance(decode_step, torch.Tensor):
        return decode_step
    if isinstance(decode_step, bool) or not isinstance(decode_step, int) or decode_step <= 0:
        raise ValueError("decode_step_1based must be a positive integer or torch.Tensor")
    return torch.tensor([decode_step], dtype=torch.int32, device=device)


def _prepare_npu_beam_selection_inputs(
    log_probs: Any,
    top_tokens: Any,
    top_probs: Any,
    sequence: Any,
    current_step: int,
) -> tuple[Any, Any, Any, Any, int, int]:
    """Validate and compact history tensors to xLLM's contiguous ``current_step + 1`` stride."""
    import torch

    if isinstance(current_step, bool) or not isinstance(current_step, int) or current_step < 0:
        raise ValueError("current_step must be a non-negative integer")
    if (
        not isinstance(log_probs, torch.Tensor)
        or not isinstance(top_tokens, torch.Tensor)
        or not isinstance(top_probs, torch.Tensor)
        or not isinstance(sequence, torch.Tensor)
    ):
        raise TypeError("beam selection inputs must be torch.Tensor instances")
    if log_probs.ndim != 2 or top_tokens.ndim != 2 or top_probs.ndim != 2 or sequence.ndim != 3:
        raise ValueError(
            "expected log_probs [rows, 1], top_tokens/top_probs [rows, K], "
            "and sequence [batch, beam_width, steps]"
        )
    if top_tokens.shape != top_probs.shape:
        raise ValueError("top_tokens and top_probs must have equal shapes")
    batch_size, beam_width, history_capacity = sequence.shape
    candidate_width = int(top_tokens.shape[1])
    if batch_size < 1 or beam_width < 1 or candidate_width < 1:
        raise ValueError("batch_size, beam_width, and candidate_width must be positive")
    if history_capacity < current_step + 1:
        raise ValueError(
            f"sequence last dimension {history_capacity} must be at least current_step + 1 "
            f"({current_step + 1})"
        )
    expected_rows = int(batch_size * beam_width)
    if (
        int(log_probs.shape[1]) != 1
        or int(top_tokens.shape[0]) != expected_rows
        or int(log_probs.shape[0]) != expected_rows
    ):
        raise ValueError(
            f"log_probs must have shape [{expected_rows}, 1] and top_tokens/top_probs "
            f"must have {expected_rows} rows"
        )
    # xLLM derives the history stride from the physical last dimension and requires
    # contiguous [batch, beam_width, current_step + 1] history without trailing capacity.
    compact_sequence = sequence[:, :, : current_step + 1].contiguous()
    return (
        log_probs.contiguous(),
        top_tokens.contiguous(),
        top_probs.contiguous(),
        compact_sequence,
        int(beam_width),
        candidate_width,
    )


class NpuBeamStepOps:
    """Lazy wrapper around Ascend NPU beam selection and unshared KV operators."""

    def beam_search_group(
        self,
        log_probs: Any,
        top_tokens: Any,
        top_probs: Any,
        sequence: Any,
        current_step: int,
        top_k: int,
    ) -> Any:
        """Select ``top_k`` survivors on NPU with compact contiguous history for xLLM."""
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        (
            log_probs_c,
            top_tokens_c,
            top_probs_c,
            compact_seq,
            beam_width,
            candidate_width,
        ) = _prepare_npu_beam_selection_inputs(
            log_probs, top_tokens, top_probs, sequence, current_step
        )
        # xLLM's native group kernel assumes step > 0, top_k % 8 == 0, top_k <= W, and K == W.
        if (
            current_step == 0
            or top_k % 8 != 0
            or top_k > beam_width
            or candidate_width != beam_width
        ):
            from vllm_gr.ops.onerec_decode import _beam_search_group_torch

            return _beam_search_group_torch(
                log_probs_c,
                top_tokens_c,
                top_probs_c,
                compact_seq,
                current_step,
                top_k,
            )
        from .xllm import require_ops

        return require_ops("beam_search_group").beam_search_group(
            log_probs_c,
            top_tokens_c,
            top_probs_c,
            compact_seq,
            current_step,
            top_k,
        )

    def beam_search_rec_final_select(
        self,
        log_probs: Any,
        top_tokens: Any,
        top_probs: Any,
        sequence: Any,
        current_step: int,
        result_width: int,
    ) -> Any:
        """Run final-step NPU beam selection with compact contiguous history for xLLM."""
        if isinstance(result_width, bool) or not isinstance(result_width, int) or result_width <= 0:
            raise ValueError("result_width must be a positive integer")
        (
            log_probs_c,
            top_tokens_c,
            top_probs_c,
            compact_seq,
            _beam_width,
            candidate_width,
        ) = _prepare_npu_beam_selection_inputs(
            log_probs, top_tokens, top_probs, sequence, current_step
        )
        if result_width % 32 != 0:
            raise ValueError(
                f"result_width must be a multiple of 32 for the NPU kernel, got {result_width}"
            )
        if candidate_width % 8 != 0:
            raise ValueError(
                f"candidate_top_k must be a multiple of 8 for the NPU kernel, got {candidate_width}"
            )
        if candidate_width > 2 * result_width:
            raise ValueError(
                f"candidate_top_k={candidate_width} exceeds the final-select merge buffer capacity "
                f"of {2 * result_width} for result_width={result_width}"
            )
        from .xllm import require_ops

        return require_ops("beam_search_rec_final_select").beam_search_rec_final_select(
            log_probs_c,
            top_tokens_c,
            top_probs_c,
            compact_seq,
            current_step,
            result_width,
        )

    def cache_unshared_kv(
        self,
        pool_k: torch.Tensor,
        pool_v: torch.Tensor,
        curr_k: torch.Tensor,
        curr_v: torch.Tensor,
        block_table: torch.Tensor,
        decode_step_1based: int | torch.Tensor,
    ) -> Any:
        from .xllm import require_ops

        return require_ops("cache_unshared_kv").cache_unshared_kv(
            pool_k,
            pool_v,
            curr_k,
            curr_v,
            block_table,
            _step_tensor(decode_step_1based, pool_k.device),
        )

    def select_unshared_kv(
        self,
        beam_index: torch.Tensor,
        pools_k: Sequence[torch.Tensor],
        pools_v: Sequence[torch.Tensor],
        block_table: torch.Tensor,
        group_token_num: torch.Tensor,
        decode_step_1based: int,
        num_beams: int,
        num_layers: int,
    ) -> Any:
        from .xllm import require_ops

        return require_ops("select_unshared_kv").select_unshared_kv(
            beam_index,
            list(pools_k),
            list(pools_v),
            block_table,
            group_token_num,
            decode_step_1based,
            num_beams,
            num_layers,
        )


def _resolve_degree_bound(offsets: torch.Tensor, bound: int, name: str) -> int:
    if isinstance(bound, bool) or not isinstance(bound, int):
        raise ValueError(f"{name} must be a non-negative integer, got {bound!r}")
    actual = int((offsets[1:] - offsets[:-1]).max().item()) if offsets.numel() > 1 else 0
    if bound < 0 or (bound != 0 and bound < actual):
        raise ValueError(f"{name} must be 0 (auto) or at least {actual}, got {bound}")
    return bound or actual


class NpuConstraintOps:
    """Lazy wrapper around Ascend NPU constrained and unconstrained Top-K ops."""

    def rec_constrained_topk(
        self,
        logits: torch.Tensor,
        sequence_group: torch.Tensor,
        first_token_ids: torch.Tensor,
        prefix1_offsets: torch.Tensor,
        prefix1_values: torch.Tensor,
        prefix1_pair_keys: torch.Tensor,
        prefix2_value_offsets: torch.Tensor,
        prefix2_values: torch.Tensor,
        temperatures: torch.Tensor,
        current_step: int,
        top_k: int,
        max_prefix1_degree: int = 0,
        max_prefix2_degree: int = 0,
    ) -> Any:
        """Dispatch xLLM constrained Top-K with CSR degree checks and BF16->FP32 widening."""
        import torch

        from .xllm import require_ops

        if current_step == 1:
            max_prefix1_degree = _resolve_degree_bound(
                prefix1_offsets, max_prefix1_degree, "max_prefix1_degree"
            )
        elif current_step == 2:
            max_prefix2_degree = _resolve_degree_bound(
                prefix2_value_offsets, max_prefix2_degree, "max_prefix2_degree"
            )
        # xLLM's BF16 constrained-topk path can read stale UB data on Ascend 910B;
        # widening BF16 to FP32 is lossless and matches AscendConstraintBackend.
        op_logits = logits.to(torch.float32) if logits.dtype == torch.bfloat16 else logits
        return require_ops("rec_constrained_topk").rec_constrained_topk(
            op_logits,
            sequence_group,
            first_token_ids,
            prefix1_offsets,
            prefix1_values,
            prefix1_pair_keys,
            prefix2_value_offsets,
            prefix2_values,
            temperatures,
            current_step,
            top_k,
            max_prefix1_degree,
            max_prefix2_degree,
        )

    def unconstrained_topk(
        self,
        logits: Any,
        temperatures: Any,
        top_k: int,
        *,
        workspace: Any = None,
    ) -> ConstraintOutput:
        """Validate inputs, run full-vocabulary NPU top-k, and return ``ConstraintOutput``."""
        import torch

        from vllm_gr.constraints.backend import ConstraintOutput

        if not isinstance(logits, torch.Tensor) or logits.ndim != 2 or min(logits.shape) < 1:
            raise ValueError("logits must be a nonempty [rows, vocab] tensor")
        if logits.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise TypeError("logits must use float16, bfloat16, or float32")
        rows = int(logits.shape[0])
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if not isinstance(temperatures, torch.Tensor):
            raise TypeError("temperatures must be a torch.Tensor")
        if temperatures.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise TypeError("temperatures must use float16, bfloat16, or float32")
        if (
            temperatures.device != logits.device
            or temperatures.ndim != 1
            or temperatures.numel() not in (1, rows)
        ):
            raise ValueError("temperatures must be one or one per row on logits.device")

        candidate_topk_mod = import_module("vllm_gr.platforms.npu.ops.candidate_topk")
        token_ids, logprobs, valid_mask = candidate_topk_mod.select_npu_candidates(
            logits,
            temperatures,
            top_k,
            workspace=workspace,
        )
        return ConstraintOutput(
            token_ids=token_ids,
            logprobs=logprobs,
            valid_mask=valid_mask,
        )


class NpuBeamAttnOps:
    """Lazy wrapper around Ascend NPU beam attention execution primitives.

    The native Ascend backend owns KV-cache scatter, prefill, and eager decode
    via ``AscendAttentionBackend`` and fused ``xattention_decode``, so
    :meth:`is_available` reports ``False`` until standalone ``BeamAttnOps``
    adapters are extracted.
    """

    def is_available(self) -> bool:
        return False

    def reshape_and_cache(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(
            "Standalone Ascend NPU reshape_and_cache adapter is not yet ready; "
            "KV-cache scatter is currently owned by AscendAttentionBackend."
        )

    def prefill_attention(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(
            "Standalone Ascend NPU prefill_attention adapter is not yet ready; "
            "prefill attention is currently owned by AscendAttentionBackend."
        )

    def cascade_attention(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(
            "Standalone Ascend NPU cascade_attention adapter is not yet ready; "
            "the native Ascend backend uses fused XAttention via "
            "vllm_gr.platforms.npu.ops.xattention."
        )

    def x_attention(
        self,
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        unshared_key: torch.Tensor,
        unshared_value: torch.Tensor,
        shared_block_tables: torch.Tensor,
        actual_shared_kvlen: torch.Tensor,
        decode_step_1based: int | torch.Tensor,
        scale_value: float = 0.0,
        *,
        out: torch.Tensor | None = None,
    ) -> Any:
        import torch

        from .xllm import require_ops

        if out is not None:
            if out.shape != query.shape:
                raise ValueError("x_attention out must have the same shape as query")
            if out.dtype != query.dtype or out.device != query.device:
                raise ValueError("x_attention out must match query dtype and device")
            if not out.is_contiguous():
                raise ValueError("x_attention out must be contiguous")
        args = (
            query,
            key_cache,
            value_cache,
            unshared_key,
            unshared_value,
            shared_block_tables,
            None,
            actual_shared_kvlen,
            _step_tensor(decode_step_1based, query.device),
            scale_value,
        )
        if out is not None:
            output_storage = out.untyped_storage().data_ptr()
            if any(
                isinstance(value, torch.Tensor)
                and value.untyped_storage().data_ptr() == output_storage
                for value in args
            ):
                raise ValueError("x_attention out must not share storage with inputs")
        result = require_ops("x_attention").x_attention(*args)
        if out is not None:
            out.copy_(result)
            return out
        return result


@dataclass(frozen=True)
class NpuOpsBundle:
    """``GROpsBundle`` implementation for the Ascend NPU backend."""

    backend_id: str = "ascend"
    capabilities: BackendCapabilities = NPU_CAPABILITIES
    beam_step: NpuBeamStepOps = field(default_factory=NpuBeamStepOps)
    constraint: NpuConstraintOps = field(default_factory=NpuConstraintOps)
    beam_attn: NpuBeamAttnOps = field(default_factory=NpuBeamAttnOps)

    def probe(self) -> OpsProbeReport:
        return probe()


__all__ = [
    "NPU_CAPABILITIES",
    "NpuBeamAttnOps",
    "NpuBeamStepOps",
    "NpuConstraintOps",
    "NpuOpsBundle",
    "probe",
]
