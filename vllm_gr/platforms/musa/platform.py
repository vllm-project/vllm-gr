# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_musa.platform import MUSAPlatform as NativeMUSAPlatform

from vllm_gr.platforms.attention import collect_legacy_attention_by_kind

from ..compat import require_runtime_version
from ..interface import GRPlatform

if TYPE_CHECKING:
    from vllm_gr.v1.worker.prefill_graph_common import BasePrefillGraphRunner


class MUSAPlatform(GRPlatform, NativeMUSAPlatform):
    backend_id = "musa"
    native_platform_type = NativeMUSAPlatform
    default_use_v2_model_runner = False

    collect_attention_by_kind = staticmethod(collect_legacy_attention_by_kind)

    def get_gr_worker_cls(self) -> str:
        return "vllm_gr.v1.worker.musa.worker.MUSAGRWorker"

    def check_environment(self) -> dict[str, str]:
        return {"vllm": require_runtime_version("vllm", "0.32.0")}

    def get_v1_prefill_graph_runner_cls(self) -> type[BasePrefillGraphRunner]:
        # The CUDA ModelRunner V1 prefill graph runner this used to return was
        # removed. Fail with an explicit migration message instead of a
        # missing-module import.
        raise NotImplementedError(
            "MUSA GR Prefill graph capture is not migrated to ModelRunner V2 yet; "
            "the CUDA ModelRunner V1 runner it reused was removed. MUSA GR is "
            "unsupported until its V2 migration lands."
        )
