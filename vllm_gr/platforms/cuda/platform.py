# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""CUDA platform extensions for GR."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.platforms.cuda import CudaPlatform, CudaPlatformBase

from .. import cuda_family, cuda_platform_plugin, get_vendor_platform
from ..interface import GRPlatform

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_gr.v1.beam.admission import BeamLimits
    from vllm_gr.v1.beam.batch_contracts import BeamBatchRequest

logger = init_logger(__name__)


def sid_exclusions_unusable(config: VllmConfig) -> str | None:
    """Why admission would refuse every list although the operator opted in, or ``None``."""
    from vllm_gr.config import ConstraintMode, GRConfig
    from vllm_gr.ops.cuda.sid_exclusions import SID_TOKEN_BITS

    gr = GRConfig.from_vllm_config(config)
    if not gr.enable_sid_exclusions:
        return None
    if gr.constraint_config.mode is not ConstraintMode.TABLE:
        return "constraint_mode is not table"
    vocab, limit = int(config.model_config.get_vocab_size()), (1 << SID_TOKEN_BITS) - 1
    if vocab > limit:
        return f"the model vocabulary has {vocab} tokens, more than {limit}"
    if gr.beam_max_decode_steps < 3:
        return f"gr.max_decode_steps={gr.beam_max_decode_steps} is below 3"
    return None


def validate_sid_exclusions(config: VllmConfig, request: BeamBatchRequest) -> None:
    """Refuse ``excluded_sids`` that the CUDA Beam runner cannot enforce, before it changes state.

    Unless the deployment can never enforce a list, ``validate_gr_device_config`` has already
    checked the request length, SID width and model vocabulary.
    """
    from vllm_gr.config import ConstraintMode, GRConfig
    from vllm_gr.ops.cuda.sid_exclusions import SID_TOKEN_BITS
    from vllm_gr.v1.beam.admission import (
        SID_EXCLUSIONS_UNAVAILABLE,
        request_has_exclusions,
    )

    from ..errors import GRDeviceRequestError

    if not request_has_exclusions(request):
        return
    gr = GRConfig.from_vllm_config(config)
    if not gr.enable_sid_exclusions:
        raise GRDeviceRequestError(SID_EXCLUSIONS_UNAVAILABLE)
    if gr.constraint_config.mode is not ConstraintMode.TABLE:
        raise GRDeviceRequestError("excluded_sids on CUDA requires constraint_mode: table")
    vocab, limit = int(config.model_config.get_vocab_size()), (1 << SID_TOKEN_BITS) - 1
    if vocab > limit:
        raise GRDeviceRequestError(
            f"excluded_sids supports a model vocabulary of at most {limit} tokens; "
            f"this model has {vocab}"
        )
    if gr.beam_max_decode_steps < 3:
        raise GRDeviceRequestError(
            "excluded_sids on CUDA needs gr.max_decode_steps of at least 3; "
            f"it is {gr.beam_max_decode_steps}"
        )


class CudaGRPlatform(GRPlatform, CudaPlatform):
    native_platform_type = CudaPlatformBase
    backend_id = "cuda"
    beam_attention_backend_cls = (
        "vllm_gr.v1.attention.backends.cuda.beam_attn.CudaBeamAttentionBackend"
    )
    canonical_constraint_backend = cuda_family.CANONICAL_CONSTRAINT_BACKEND
    supports_online_trie_reload = True
    default_worker_decision = cuda_family.DEFAULT_WORKER_DECISION
    supports_unconstrained = cuda_family.SUPPORTS_UNCONSTRAINED
    supports_dynamic_width = cuda_family.SUPPORTS_DYNAMIC_WIDTH
    #: The Beam runner enforces lists at SID step 2; gr.enable_sid_exclusions still gates them.
    supports_sid_exclusions = True
    supports_short_suffix_attention = True

    @classmethod
    def reset_global_graph_pool(cls) -> None:
        # Wrappers imported before the worker installed the GR platform may
        # still capture through the vendor class. vLLM resets the current
        # class at shutdown, which otherwise shadows the old pool on its base.
        super().reset_global_graph_pool()
        vendor = get_vendor_platform()
        if isinstance(vendor, CudaPlatformBase) and not isinstance(vendor, GRPlatform):
            vendor.reset_global_graph_pool()

    def get_gr_worker_cls(self) -> str:
        return cuda_family.WORKER_CLS

    def check_and_update_gr_config(self, config: VllmConfig) -> None:
        cuda_family.check_and_update_gr_config(config, "CUDA")
        if (reason := sid_exclusions_unusable(config)) is not None:
            logger.warning(
                "gr.enable_sid_exclusions is on, but every excluded_sids request will be "
                "refused: %s",
                reason,
            )

    def get_beam_limits(self, config: VllmConfig) -> BeamLimits:
        limits = super().get_beam_limits(config)
        if limits.supports_sid_exclusions and sid_exclusions_unusable(config) is not None:
            # Offer no lists up front; validate_gr_request still names the reason.
            limits = replace(limits, supports_sid_exclusions=False)
        return limits

    def validate_gr_request(self, config: VllmConfig, request: BeamBatchRequest | None) -> None:
        if request is not None:
            validate_sid_exclusions(config, request)

    def check_environment(self) -> dict[str, str]:
        from ..compat import check_vllm_runtime

        if cuda_platform_plugin() is None:
            raise RuntimeError("CUDA integration requires the native CUDA platform")

        report = check_vllm_runtime()
        report["platform"] = "cuda"
        return report
