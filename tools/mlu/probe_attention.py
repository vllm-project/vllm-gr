# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Probe the paged-prefix and private-suffix Attention route on one MLU."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from importlib import metadata

BLOCK_SIZE = 16
PREFIX_LENGTH = 19
ATOL = 0.02
LSE_ATOL = 0.002


def flash_attention(query, key, value, kv_length, block_tables=None, *, causal=False):
    import torch
    from vllm_mlu import _mlu_ops

    batch, query_length, heads, head_size = query.shape
    packed_query = query.flatten(0, 1)
    output = torch.empty_like(packed_query)
    if block_tables is None:
        key = key.flatten(0, 1)
        value = value.flatten(0, 1)
    query_lengths = torch.arange(batch + 1, dtype=torch.int32, device=query.device) * query_length
    kv_lengths = torch.arange(batch + 1, dtype=torch.int32, device=query.device) * kv_length
    output, lse = _mlu_ops.flash_attention(
        q=packed_query,
        k=key,
        v=value,
        out=output,
        cu_seq_lens_q=query_lengths,
        cu_seq_lens_kv=kv_lengths,
        alibi_slope=None,
        attn_bias=None,
        max_seq_len_q=query_length,
        max_seq_len_kv=kv_length,
        softmax_scale=1.0 / math.sqrt(head_size),
        is_causal=causal,
        compute_dtype=torch.float32,
        return_lse=True,
        block_tables=block_tables,
    )
    if lse is None or lse.dtype != torch.float32 or lse.device != query.device:
        raise RuntimeError("Attention did not return an FP32 LSE on the MLU")
    if output.dtype != query.dtype or output.device != query.device:
        raise RuntimeError("Attention output dtype or device differs from the query")
    if lse.shape != (heads, batch * query_length):
        raise RuntimeError(f"Unexpected packed Attention LSE shape: {tuple(lse.shape)}")
    return output.reshape_as(query), lse.transpose(0, 1).reshape(batch, query_length, heads)


def reference_attention(query, key, value, *, causal=False):
    import torch

    group_size = query.shape[2] // key.shape[2]
    key = key.float().repeat_interleave(group_size, dim=2)
    value = value.float().repeat_interleave(group_size, dim=2)
    scores = torch.einsum("bqhd,bkhd->bhqk", query.float(), key) / math.sqrt(query.shape[-1])
    if causal:
        mask = torch.ones(scores.shape[-2:], dtype=torch.bool, device=scores.device).triu(1)
        scores.masked_fill_(mask, -torch.inf)
    output = torch.einsum("bhqk,bkhd->bqhd", scores.softmax(dim=-1), value)
    return output, scores.logsumexp(dim=-1).transpose(1, 2)


def page_cache(tensor):
    import torch

    tokens, heads, head_size = tensor.shape
    pages = (tokens + BLOCK_SIZE - 1) // BLOCK_SIZE
    padded = torch.full(
        (pages * BLOCK_SIZE, heads, head_size), 11, dtype=tensor.dtype, device=tensor.device
    )
    padded[:tokens].copy_(tensor)
    # Reverse the physical page order so a wrong block-table lookup visibly fails.
    return padded.reshape(pages, BLOCK_SIZE, heads, head_size).transpose(1, 2).flip(0).contiguous()


def compare(output, lse, expected, expected_lse):
    output_error = (output.float() - expected).abs().max().item()
    lse_error = (lse - expected_lse).abs().max().item()
    finite_output = math.isfinite(output_error)
    finite_lse = math.isfinite(lse_error)
    return {
        "output_max_abs_error": output_error if finite_output else str(output_error),
        "lse_max_abs_error": lse_error if finite_lse else str(lse_error),
        "passed": finite_output and finite_lse and output_error <= ATOL and lse_error <= LSE_ATOL,
    }


def probe_prefill(prefix_k, prefix_v, paged_k, paged_v, pages, heads):
    import torch

    query = torch.randn(
        1,
        PREFIX_LENGTH,
        heads,
        prefix_k.shape[-1],
        dtype=prefix_k.dtype,
        device=prefix_k.device,
    )
    output, lse = flash_attention(query, paged_k, paged_v, PREFIX_LENGTH, pages[None], causal=True)
    expected, expected_lse = reference_attention(query, prefix_k[None], prefix_v[None], causal=True)
    return compare(output, lse, expected, expected_lse)


def probe_decode_case(prefix_k, prefix_v, paged_k, paged_v, pages, heads, width, suffix_length):
    import torch

    device = prefix_k.device
    kv_heads, head_size = prefix_k.shape[1:]
    options = {"device": device, "dtype": prefix_k.dtype}
    torch.mlu.synchronize(device)
    torch.mlu.reset_peak_memory_stats(device)
    initial_bytes = torch.mlu.memory_allocated(device)
    query = torch.randn(width, 1, heads, head_size, **options)
    private_k = torch.randn(width, suffix_length, kv_heads, head_size, **options)
    private_v = torch.randn_like(private_k)
    if suffix_length == 2 and width > 1:
        parents = torch.arange(width, device=device).div(2, rounding_mode="floor")
        private_k = private_k.index_select(0, parents)
        private_v = private_v.index_select(0, parents)
    block_table = pages.expand(width, -1).contiguous()
    prefix_out, prefix_lse = flash_attention(query, paged_k, paged_v, PREFIX_LENGTH, block_table)
    suffix_out, suffix_lse = flash_attention(query, private_k, private_v, suffix_length)
    lse = torch.logaddexp(prefix_lse, suffix_lse)
    output = prefix_out.float() * (prefix_lse - lse).exp().unsqueeze(-1) + suffix_out.float() * (
        suffix_lse - lse
    ).exp().unsqueeze(-1)
    dense_k = torch.cat((prefix_k.unsqueeze(0).expand(width, -1, -1, -1), private_k), dim=1)
    dense_v = torch.cat((prefix_v.unsqueeze(0).expand(width, -1, -1, -1), private_v), dim=1)
    expected, expected_lse = reference_attention(query, dense_k, dense_v)
    errors = compare(output, lse, expected, expected_lse)
    torch.mlu.synchronize(device)
    return {
        "width": width,
        "suffix_length": suffix_length,
        "probe_peak_delta_bytes": torch.mlu.max_memory_allocated(device) - initial_bytes,
        **errors,
    }


def probe(device, heads, kv_heads, head_size, widths):
    import torch

    options = {"device": device, "dtype": torch.bfloat16}
    prefix_k = torch.randn(PREFIX_LENGTH, kv_heads, head_size, **options)
    prefix_v = torch.randn_like(prefix_k)
    paged_k = page_cache(prefix_k)
    paged_v = page_cache(prefix_v)
    pages = torch.arange(paged_k.shape[0] - 1, -1, -1, dtype=torch.int32, device=device)
    prefill = probe_prefill(prefix_k, prefix_v, paged_k, paged_v, pages, heads)
    # Helpers return only scalar measurements, releasing their temporary tensors
    # before the next case takes a baseline with just the shared prefix resident.
    decode = [
        probe_decode_case(prefix_k, prefix_v, paged_k, paged_v, pages, heads, width, suffix_length)
        for width in widths
        for suffix_length in (1, 2)
    ]
    return {"prefill": prefill, "decode": decode}


def collect_report(args: argparse.Namespace):
    import torch
    import torch_mlu  # noqa: F401 - Register the MLU device backend.

    device = torch.device(f"mlu:{args.device_index}")
    torch.mlu.set_device(device)
    torch.manual_seed(20261203)
    with torch.inference_mode():
        result = probe(device, args.heads, args.kv_heads, args.head_size, args.widths)
    return {
        "device": str(device),
        "board": torch.mlu.get_device_name(device),
        "vllm_mlu": metadata.version("vllm-mlu"),
        "torch_mlu_ops": metadata.version("torch-mlu-ops"),
        "layout": "LBHNC",
        "block_size": BLOCK_SIZE,
        "prefix_length": PREFIX_LENGTH,
        "heads": args.heads,
        "kv_heads": args.kv_heads,
        "head_size": args.head_size,
        "output_atol": ATOL,
        "lse_atol": LSE_ATOL,
        "memory_scope": "Per Decode case including the dense reference with shared prefix resident",
        **result,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-size", type=int, default=128)
    parser.add_argument(
        "--widths", type=int, nargs="+", choices=(1, 4, 32, 128), default=[1, 4, 32, 128]
    )
    args = parser.parse_args()
    if args.device_index < 0 or min(args.heads, args.kv_heads, args.head_size) < 1:
        parser.error("Specify a non-negative device index and positive Attention dimensions")
    if args.heads % args.kv_heads:
        parser.error("The query head count must be divisible by the KV head count")
    stdout_fd = sys.stdout.fileno()
    sys.stdout.flush()
    with os.fdopen(os.dup(stdout_fd), "w", encoding="utf-8") as report_stream:
        # Native imports and shutdown diagnostics can write directly to stdout.
        os.dup2(sys.stderr.fileno(), stdout_fd)
        try:
            report = collect_report(args)
        except Exception as error:  # noqa: BLE001 - Emit structured startup and device failures.
            report = {"probe_error": {"exception": type(error).__name__, "message": str(error)}}
            passed = False
        else:
            passed = report["prefill"]["passed"] and all(
                case["passed"] for case in report["decode"]
            )
        print(json.dumps(report, indent=2, allow_nan=False), file=report_stream)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
