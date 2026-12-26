# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import hashlib
import logging
from pathlib import Path

import torch
import torch._inductor.pattern_matcher as pm
from torch._inductor.pattern_matcher import PatternMatcherPass
from vllm.compilation.passes.inductor_pass import enable_fake_mode
from vllm.compilation.passes.vllm_inductor_pass import VllmInductorPass
from vllm.config import get_layers_from_vllm_config
from vllm.model_executor.layers.attention import Attention
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_gr.models import model_features


def _fused_qkv(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    q_size: int,
    kv_size: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Import the Ascend Triton backend only when the actual NPU op executes;
    # host/FakeTensor reflection does not initialize an accelerator.
    from ..ops.triton.qkv_kernel import fused_qkv_rmsnorm_rope

    return fused_qkv_rmsnorm_rope(
        qkv, q_weight, k_weight, cos_sin_cache, positions, q_size, kv_size, eps
    )


def _fused_qkv_fake(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    q_size: int,
    kv_size: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens = qkv.shape[0]
    return (
        qkv.new_empty((tokens, q_size)),
        qkv.new_empty((tokens, kv_size)),
        qkv.new_empty((tokens, kv_size)),
    )


direct_register_custom_op(
    op_name="gr_ascend_qkv_rmsnorm_rope",
    op_func=_fused_qkv,
    fake_impl=_fused_qkv_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


# This follows the observed npugraph_ex post-grad FX chain, not a guessed
# public-model pattern: split -> reshape -> npu_rms_norm -> two reshapes
# -> npu_mrope (NeoX default) -> q/k getitems, plus the original V split.

logger = logging.getLogger(__name__)


def _trace_qkv_pattern(*args, **kwargs):
    gm = pm.fwd_only(*args, **kwargs, run_functional_passes=False)
    gm.graph.eliminate_dead_code()
    # npugraph_ex performs its view_to_reshape normalization before the
    # custom post-grad pass. Match exactly that emitted ATen representation.
    for node in gm.graph.nodes:
        if node.target == torch.ops.aten.view.default:
            node.target = torch.ops.aten.reshape.default
    gm.recompile()
    return gm


def register_qkv_pattern(patterns, q_size, kv_size, eps, dtype, device):
    def pattern(qkv, q_weight, k_weight, cos_sin_cache, positions):
        try:
            q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
        except ValueError as error:
            # PyTorch treats RuntimeError as a retrace mismatch.
            raise RuntimeError from error
        tokens = qkv.shape[0]

        def norm(x, weight):
            if eps == 1e-6:
                # The observed npu_rms_norm graph elides its default epsilon.
                return torch.ops.npu.npu_rms_norm.default(x, weight)[0]
            return torch.ops.npu.npu_rms_norm.default(x, weight, eps)[0]

        # Match Qwen3's view before RMSNorm. Tracing reshape here resolves -1
        # to a concrete head count, unlike the inferred dimension in the FX graph.
        q_norm = norm(q.view(tokens, -1, 128), q_weight).reshape(tokens, q_size)
        k_norm = norm(k.view(tokens, -1, 128), k_weight).reshape(tokens, kv_size)
        q_rot, k_rot = torch.ops.npu.npu_mrope.default(
            positions,
            q_norm.reshape(tokens, -1),
            k_norm.reshape(tokens, -1),
            cos_sin_cache,
            128,
            mrope_section=[0, 0, 0],
        )
        # Actual post-grad graph goes straight from mrope getitems to
        # Attention's downstream reshape; there is no extra clone/view here.
        return q_rot, k_rot, v

    def replacement(qkv, q_weight, k_weight, cos_sin_cache, positions):
        return torch.ops.vllm.gr_ascend_qkv_rmsnorm_rope.default(
            qkv, q_weight, k_weight, cos_sin_cache, positions, q_size, kv_size, eps
        )

    def layout_check(match):
        # Inductor's pattern language can abstract scalar/list/string arguments.
        # Validate the actual operator semantics before fusing, not only shape.
        rope = next(n for n in match.nodes if n.target == torch.ops.npu.npu_mrope.default)
        if (
            rope.args[4] != 128
            or tuple(rope.kwargs.get("mrope_section", ())) != (0, 0, 0)
            or rope.kwargs.get("rotary_mode", "half") != "half"
            or rope.kwargs.get("cache_mode", "default") != "default"
        ):
            return False
        norms = [n for n in match.nodes if n.target == torch.ops.npu.npu_rms_norm.default]
        if any(
            (n.args[2] if len(n.args) > 2 else n.kwargs.get("epsilon", 1e-6)) != eps for n in norms
        ):
            return False
        split = next(n for n in match.nodes if n.target == torch.ops.aten.split_with_sizes.default)
        if tuple(split.args[1]) != (q_size, kv_size, kv_size) or (
            split.args[2] if len(split.args) > 2 else split.kwargs.get("dim", 0)
        ) not in (-1, 1):
            return False
        qkv, qw, kw, cache, positions = (
            match.kwargs[name].meta["val"]
            for name in ("qkv", "q_weight", "k_weight", "cos_sin_cache", "positions")
        )
        # The SIMD kernel needs a packed contiguous QKV and full 128-wide
        # cache. Unsupported patterns continue to the existing fast native
        # npu_rms_norm/npu_mrope implementation without any runtime dispatch.
        return (
            qkv.ndim == 2
            and qkv.shape[1] == q_size + 2 * kv_size
            and qkv.is_contiguous()
            and qkv.dtype == dtype
            and qw.shape == kw.shape == (128,)
            and qw.dtype == kw.dtype == cache.dtype == dtype
            and qw.is_contiguous()
            and kw.is_contiguous()
            and cache.ndim == 2
            and cache.shape[1] == 128
            and cache.is_contiguous()
            and positions.ndim == 1
            and positions.dtype == torch.int64
            and positions.is_contiguous()
        )

    inputs = [
        torch.empty((5, q_size + 2 * kv_size), device=device, dtype=dtype),
        torch.empty((128,), device=device, dtype=dtype),
        torch.empty((128,), device=device, dtype=dtype),
        torch.empty((1024, 128), device=device, dtype=dtype),
        torch.empty((5,), device=device, dtype=torch.int64),
    ]
    pm.register_replacement(
        pattern, replacement, inputs, _trace_qkv_pattern, patterns, extra_check=layout_check
    )


def apply_qkv_patterns(patterns, graph):
    count = patterns.apply(graph)
    if count:
        # The replacement consumes the norm's detached weights, which can be
        # defined later than the original split node in the FX graph.
        pm.stable_topological_sort(graph)
    return count


class QkNormRopeFusionPass(VllmInductorPass):
    """Fuse the supported Qwen3 full-head NeoX attention input preparation."""

    @enable_fake_mode
    def __init__(self, config):
        super().__init__(config)
        self.patterns = PatternMatcherPass(pass_name="gr_ascend_qk_norm_rope")
        self.geometries: tuple[tuple[int, int], ...] = ()
        self.eps = None
        model = config.model_config
        dtype = model.dtype
        if (
            dtype not in (torch.bfloat16, torch.float16)
            or not model_features(model.hf_text_config.model_type).fused_qkv
        ):
            return
        self.geometries = tuple(
            sorted(
                {
                    (layer.num_heads * 128, layer.num_kv_heads * 128)
                    for layer in get_layers_from_vllm_config(config, Attention).values()
                    if layer.head_size == 128
                }
            )
        )
        self.eps = float(config.model_config.hf_text_config.rms_norm_eps)
        for q_size, kv_size in self.geometries:
            register_qkv_pattern(
                self.patterns, q_size, kv_size, self.eps, dtype, config.device_config.device
            )

    def __call__(self, graph):
        self.matched_count = apply_qkv_patterns(self.patterns, graph)
        if self.matched_count:
            # A matched compiled graph must use the actual Ascend kernel.
            # Import its CANN Triton extensions before codegen/cache save.
            try:
                from ..ops.triton.qkv_kernel import fused_qkv_rmsnorm_rope  # noqa: F401
            except ImportError as error:
                raise RuntimeError(
                    "Ascend QKV fusion requires Triton-Ascend with CANN extensions"
                ) from error
            logger.info("Fused %d Ascend QKV+QK RMSNorm+RoPE patterns", self.matched_count)

    def uuid(self):
        kernel_sha = hashlib.sha256(
            (Path(__file__).parents[1] / "ops/triton/qkv_kernel.py").read_bytes()
        ).hexdigest()
        return self.hash_source(
            self,
            register_qkv_pattern,
            _trace_qkv_pattern,
            apply_qkv_patterns,
            _fused_qkv,
            _fused_qkv_fake,
            repr(self.geometries),
            repr(self.eps),
            kernel_sha,
        )
