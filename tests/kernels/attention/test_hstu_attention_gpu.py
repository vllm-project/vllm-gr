# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Compare packed CUDA HSTU attention with per-request FP32 SiLU attention."""

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tests.helpers.hstu_attention import (
    _declared_hstu_built_head_sizes,
    _hstu_build_skip_reason,
    _hstu_dtype_runtime_skip_reason,
    _hstu_dtype_skip_reason,
    make_attached_metadata,
    make_hstu_impl,
)

pytestmark = [pytest.mark.l2, pytest.mark.gpu_test]

# Folded rows of sample A (context, two history items, two candidates) followed
# by sample B (context, one history item, one candidate).
_ROWS = 8
_HEADS = 4
_HEAD_DIM = 128
_CANDIDATE = 3  # first candidate of request A in the folded layout


def _reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    outputs: list[torch.Tensor] = []
    # Folded lengths 5 and 3 include one user token. A target can see
    # all history and itself, but no other targets.
    for start, end, count in [(0, 5, 2), (5, 8, 1)]:
        idx = torch.arange(end - start)
        allowed = (idx[:, None] >= idx[None, :]) & (idx[None, :] < end - start - count)
        allowed.fill_diagonal_(True)
        scores = (
            torch.einsum("thd,shd->hts", q[start:end].float(), k[start:end].float()) * 128**-0.5
        )
        probs = torch.nn.functional.silu(scores) * allowed / 5
        outputs.append(torch.einsum("hts,shd->thd", probs, v[start:end].float()))
    return torch.cat(outputs)


def _cuda_impl(dtype: torch.dtype) -> Any:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from vllm.platforms.interface import DeviceCapability

    from vllm_gr.v1.attention.backends.cuda.hstu_attn import (
        CudaHSTUAttentionBackend,
        CudaHSTUAttentionImpl,
    )

    compute_capability = DeviceCapability(*torch.cuda.get_device_capability())
    if not CudaHSTUAttentionBackend.supports_compute_capability(compute_capability):
        pytest.skip("requires a supported CUDA compute capability")
    capability = (compute_capability.major, compute_capability.minor)
    skip_reason = _hstu_build_skip_reason(_HEAD_DIM, _declared_hstu_built_head_sizes(capability))
    if skip_reason is not None:
        pytest.skip(skip_reason)
    skip_reason = _hstu_dtype_skip_reason(dtype, capability)
    if skip_reason is not None:
        pytest.skip(skip_reason)
    return make_hstu_impl(
        CudaHSTUAttentionImpl,
        num_heads=_HEADS,
        num_kv_heads=_HEADS,
        head_size=_HEAD_DIM,
    )


def _ranking_metadata(device: str | torch.device) -> SimpleNamespace:
    _, meta = make_attached_metadata([4, 2], [2, 1], device=device)
    return meta


@pytest.mark.skipif(  # type: ignore[misc]
    not torch.cuda.is_available(), reason="requires CUDA"
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])  # type: ignore[misc]
def test_packed_attention(dtype: torch.dtype) -> None:
    pytest.importorskip("hstu", reason="requires the standalone FBGEMM HSTU extension")
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("requires CUDA BF16 support")
    impl = _cuda_impl(dtype)

    gen = torch.Generator().manual_seed(611)
    cpu = [torch.randn((8, 4, 128), generator=gen).to(dtype) for _ in range(3)]
    expected = _reference(*cpu)
    q, k, v = [x.cuda() for x in cpu]
    meta = _ranking_metadata("cuda")
    out = torch.full_like(q, float("nan"))
    try:
        assert impl.forward(None, q, k, v, torch.empty(0, device="cuda"), meta, out) is out
    except RuntimeError as exc:
        skip_reason = _hstu_dtype_runtime_skip_reason(
            dtype, torch.cuda.get_device_capability(), exc
        )
        if skip_reason is None:
            raise
        pytest.skip(skip_reason)
    assert torch.isfinite(out).all()
    tol = 2e-2 if dtype == torch.bfloat16 else 3e-3
    torch.testing.assert_close(out.cpu().float(), expected, atol=tol, rtol=tol)


@pytest.mark.skipif(  # type: ignore[misc]
    not torch.cuda.is_available(), reason="requires CUDA"
)
def test_candidate_isolation() -> None:
    """One candidate's K/V must not reach another row.

    Sample A folds to rows 0-4 (context, history, two candidates) and sample B
    to rows 5-7. Perturbing the first candidate of A (row 3) may only change
    row 3: neither A's history, nor A's other candidate, nor B may move.
    """
    pytest.importorskip("hstu", reason="requires the standalone FBGEMM HSTU extension")
    if not torch.cuda.is_bf16_supported():
        pytest.skip("requires CUDA BF16 support")
    impl = _cuda_impl(torch.bfloat16)
    torch.manual_seed(611)
    cpu = [torch.randn((_ROWS, _HEADS, _HEAD_DIM)) for _ in range(3)]
    query, key, value = [x.to(torch.bfloat16) for x in cpu]
    reference = _reference(query.float(), key.float(), value.float())
    meta = _ranking_metadata("cuda")

    def run(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        tensors = [x.cuda() for x in (q, k, v)]
        out = torch.full_like(tensors[0], float("nan"))
        assert impl.forward(None, *tensors, torch.empty(0, device="cuda"), meta, out) is out
        return out.cpu().float()

    base = run(query, key, value)
    assert torch.isfinite(base).all() and base.count_nonzero() > 0.5 * base.numel()
    torch.testing.assert_close(base, reference, atol=2e-2, rtol=2e-2)

    pert_key, pert_value = key.clone(), value.clone()
    pert_key[_CANDIDATE] = key[_CANDIDATE] * 4 + 3
    pert_value[_CANDIDATE] = value[_CANDIDATE] * 4 + 3
    perturbed = run(query, pert_key, pert_value)
    assert torch.isfinite(perturbed).all()

    # The perturbation is well scoped in exact arithmetic: only row 3 moves.
    expected = _reference(query.float(), pert_key.float(), pert_value.float())
    assert torch.equal(expected[:_CANDIDATE], reference[:_CANDIDATE])
    assert torch.equal(expected[_CANDIDATE + 1 :], reference[_CANDIDATE + 1 :])
    assert not torch.equal(expected[_CANDIDATE], reference[_CANDIDATE])
    torch.testing.assert_close(perturbed, expected, atol=2e-2, rtol=2e-2)

    # The perturbed candidate itself must show an observable change, otherwise
    # the isolation assertions below would pass on a dead kernel.
    changed = (perturbed[_CANDIDATE] - base[_CANDIDATE]).abs().max()
    assert changed > 1e-2 * base[_CANDIDATE].abs().max()

    others = [row for row in range(_ROWS) if row != _CANDIDATE]
    torch.testing.assert_close(perturbed[others], base[others], atol=1e-3, rtol=1e-3)
