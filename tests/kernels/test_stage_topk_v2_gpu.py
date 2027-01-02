# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Stage-specialized kernels preserve the authoritative device step and exact scores."""

# mypy: disable-error-code="no-untyped-def,no-untyped-call"

import pytest
import torch

from tests.kernels.test_rec_constrained_topk_gpu import _wide_window_inputs
from vllm_gr.ops.cuda.rec_constrained_topk import (
    _rec_constrained_topk_cuda_out_unchecked as select,
)
from vllm_gr.ops.cuda.rec_constrained_topk import (
    select_constrained_slices_cuda_out,
)

pytestmark = [
    pytest.mark.l2,
    pytest.mark.gpu_test,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
]


@pytest.mark.parametrize("degree", [1024, 1025])
def test_stage_pair_lookup_at_row_boundary(degree):
    # A short row followed by a full row. Its last pair must be reachable
    # even when K and the third-token degree are both one.
    vocab = 2 * degree + 1
    prefixes = [[0, 1], [1, 1], [1, 2 * degree - 1], [1, 2], [2, 1], [-1, 1], [1, vocab]]
    rows = len(prefixes)
    device = torch.device("cuda")
    first = torch.arange(2, dtype=torch.int32, device=device)
    offsets = torch.full((vocab + 1,), degree + 1, dtype=torch.int32, device=device)
    offsets[:2] = first
    second = torch.arange(1, 2 * degree, 2, dtype=torch.int32, device=device)
    keys = torch.cat((second[:1].long(), second.long() + vocab))
    third = torch.arange(degree + 1, dtype=torch.int32, device=device)
    tokens = torch.empty((rows, 1), dtype=torch.int32, device=device)
    scores = torch.empty((rows, 1), dtype=torch.float32, device=device)
    valid = torch.empty((rows, 1), dtype=torch.bool, device=device)
    counts = torch.empty(rows, dtype=torch.int32, device=device)
    select(
        torch.zeros((rows, vocab), dtype=torch.bfloat16, device=device),
        torch.tensor(prefixes, dtype=torch.int32, device=device),
        first,
        offsets,
        torch.cat((second[:1], second)),
        keys,
        torch.arange(degree + 2, dtype=torch.int32, device=device),
        third,
        torch.ones(1, device=device),
        0,
        1,
        degree,
        1,
        tokens,
        scores,
        valid,
        counts,
        vocab_offset=0,
        table_vocab_size=vocab,
        out_wire_logprobs=None,
        device_step=torch.tensor([2], dtype=torch.int32, device=device),
        specialize_steps=True,
    )
    assert tokens[:, 0].tolist() == [0, 1, degree, 0, 0, 0, 0]
    assert counts.tolist() == [1, 1, 1, 0, 0, 0, 0]
    assert torch.equal(valid[:, 0], counts.bool())


@pytest.mark.parametrize("allow_unstable", [False, True])
@pytest.mark.parametrize("k", [127, 1024])
def test_stage_fp32_radix_low_byte_and_tie_order(allow_unstable, k):
    # The model head can produce FP32 logits even for BF16 weights. The
    # cutoff bin needs one survivor in rows 0/1, two in row 2 and K in row 3.
    rows, vocab, degree = 4, 8192, 5939
    args = _wide_window_inputs(torch.float32, rows, vocab, degree)
    logits = args[0].fill_(-4)
    args[-1].fill_(1)
    logits[:2, : k - 1] = 4
    logits[0, 20] = 6
    logits[2, : k - 2] = 4
    eps = torch.finfo(torch.float32).eps
    logits[:, k:degree] = 1
    logits[:, [1024, 2048, 4096]] = 1 + 75 * eps
    logits[1, k:degree] = -1 - 100 * eps
    logits[1, degree - 1] = -1 - eps
    tokens, scores, valid, counts = select(
        *args,
        0,
        k,
        degree,
        degree,
        torch.empty((rows, k), dtype=torch.int32, device="cuda"),
        torch.empty((rows, k), dtype=torch.float32, device="cuda"),
        torch.empty((rows, k), dtype=torch.bool, device="cuda"),
        torch.empty(rows, dtype=torch.int32, device="cuda"),
        vocab_offset=0,
        table_vocab_size=vocab,
        out_wire_logprobs=None,
        device_step=torch.tensor([int(allow_unstable)], dtype=torch.int32, device="cuda"),
        specialize_steps=True,
        defer_decode_sort=allow_unstable,
    )
    expected = logits[:, :degree].argsort(dim=1, descending=True, stable=True)[:, :k]
    if allow_unstable:
        assert not torch.equal(tokens, expected)
        assert torch.equal(tokens.sort(dim=1).values, expected.sort(dim=1).values)
    else:
        assert torch.equal(tokens, expected)
    assert valid.all() and (counts == degree).all()
    torch.testing.assert_close(scores, logits.log_softmax(1).gather(1, tokens.long()))


@pytest.mark.parametrize("degree", [8, 9])
@pytest.mark.parametrize("defer", [False, True])
def test_short_row_respects_projected_window(degree, defer):
    # Both sides of the short-row cutoff. The first two legal IDs fall
    # outside the window, so taking the first count edges would be wrong.
    rows, vocab, k = 2, 256, 8
    logits, prefixes, *tables, temps = _wide_window_inputs(torch.bfloat16, rows, vocab, degree)
    logits[0].zero_()
    logits[1] = torch.arange(vocab, device="cuda")
    tokens, scores, valid, counts = select(
        logits[:, 2:],
        prefixes,
        *tables,
        temps,
        0,
        k,
        degree,
        256,
        torch.empty((rows, k), device="cuda", dtype=torch.int32),
        torch.empty((rows, k), device="cuda"),
        torch.empty((rows, k), device="cuda", dtype=torch.bool),
        torch.empty(rows, device="cuda", dtype=torch.int32),
        vocab_offset=2,
        table_vocab_size=vocab,
        out_wire_logprobs=None,
        device_step=torch.tensor([2], dtype=torch.int32, device="cuda"),
        specialize_steps=True,
        defer_decode_sort=defer,
    )
    assert (counts == degree - 2).all()
    assert torch.equal(valid, torch.arange(k, device="cuda") < counts[:, None])
    active = tokens[:, : degree - 2]
    expected = torch.arange(2, degree, device="cuda")
    if defer:
        assert (active.sort(dim=1).values == expected).all()
    else:
        assert torch.equal(active[0], expected)
        assert torch.equal(active[1], expected.flip(0))
    reference = logits[:, 2:].float().log_softmax(1)
    torch.testing.assert_close(scores[:, : degree - 2], reference.gather(1, active.long() - 2))


@pytest.mark.parametrize("vocab", [3071, 6144, 24573, 24576])
def test_stage_fp32_window_matches_streaming_tile_order(vocab):
    # A 4096-lane candidate block can change the reduction layout of a
    # flattened pair of 2048-column tiles, even for a fully aligned window.
    _check_window_order(torch.float32, vocab, (2628, 1123, 201), 128, 0.6, (0,))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_stage_root_shares_window_layout(dtype):
    # A 1249-entry root rounds up to exactly one 2048-column window tile.
    # Pairing tiles here can shift scores by one ULP on all three steps.
    _check_window_order(dtype, 10240, (1249, 1249, 1249), 127, 0.7, (0, 1, 2))


def _check_window_order(dtype, vocab, degrees, k, temperature, stages):
    rows = 512
    degree, second, third = degrees
    logits, prefixes, *tables, temps = _wide_window_inputs(dtype, rows, vocab, degree)
    temps.fill_(temperature)
    step = torch.zeros(1, dtype=torch.int32, device="cuda")
    actual = (
        torch.empty((rows, k), dtype=torch.int32, device="cuda"),
        torch.empty((rows, k), dtype=torch.float32, device="cuda"),
        torch.empty((rows, k), dtype=torch.bool, device="cuda"),
        torch.empty(rows, dtype=torch.int32, device="cuda"),
    )
    expected = tuple(torch.empty_like(t) for t in actual)
    # All levels have the same legal IDs. Widen exactly before streaming
    # so the reference uses a 4-wide FP32 load even for half inputs.
    reference_logits = logits.float()
    select_constrained_slices_cuda_out(
        [(0, reference_logits)],
        prefixes,
        tuple(tables),
        temps,
        0,
        k,
        expected,
        candidate_logits=reference_logits.new_empty((rows, 1 << (degree - 1).bit_length())),
        denominator_stats=reference_logits.new_empty((rows, 2)),
        vocab_offset=0,
        vocab_size=vocab,
        table_vocab_size=vocab,
        device_step=step,
    )
    for stage in stages:
        step.fill_(stage)
        select(
            logits,
            prefixes,
            *tables,
            temps,
            0,
            k,
            second,
            third,
            *actual,
            vocab_offset=0,
            table_vocab_size=vocab,
            out_wire_logprobs=None,
            device_step=step,
            specialize_steps=True,
        )
        for new, reference in zip(actual, expected):
            torch.testing.assert_close(new, reference, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("k", [1, 7, 127, 128, 129, 1024])
@pytest.mark.parametrize("case", ["normal", "large", "ties", "invalid", "nan"])
def test_stage_capacities_and_graph_replay(dtype, k, case):
    args = list(_wide_window_inputs(dtype, 8, 24576, 5939))
    # Complete degree bounds differ substantially, as in the real OneRec table.
    args[3].fill_(478)
    args[3][0] = 0
    args[4] = args[4][:478]
    args[6][1] = 34
    args[7] = args[7][:34]
    if case == "ties":
        args[0].zero_()
    elif case == "large":
        args[0].mul_(10)
    elif case == "invalid":
        args[1][-1].fill_(-1)
    elif case == "nan":
        args[0][0, 1] = float("nan")
    step = torch.zeros(1, dtype=torch.int32, device="cuda")

    def output():
        return (
            torch.empty((8, k), dtype=torch.int32, device="cuda"),
            torch.empty((8, k), dtype=torch.float32, device="cuda"),
            torch.empty((8, k), dtype=torch.bool, device="cuda"),
            torch.empty(8, dtype=torch.int32, device="cuda"),
        )

    baseline, specialized = output(), output()

    def run(out, specialize):
        select(
            *args,
            0,
            k,
            478,
            34,
            *out,
            vocab_offset=0,
            table_vocab_size=24576,
            out_wire_logprobs=None,
            device_step=step,
            specialize_steps=specialize,
        )

    run(specialized, True)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(specialized, True)
    for value in (0, 1, 2, 1, -1, 5):
        step.fill_(value)
        run(baseline, False)
        graph.replay()
        for old, new in zip(baseline, specialized):
            torch.testing.assert_close(new, old, rtol=0, atol=0, equal_nan=True)


def test_stage_specialization_preserves_multi_trie_roots():
    from vllm_gr.constraints.backend import ConstraintMetadata
    from vllm_gr.constraints.loader import _upload_cuda_backend

    table = _stage_tries()
    # The larger root requires capacities (16, 8, 4) at K=4. Ascending
    # logits make candidates beyond a wrongly truncated capacity win Top-K.
    assert table.root_offsets.tolist() == [0, 3, 12]
    assert (table.metadata.max_prefix1_degree, table.metadata.max_prefix2_degree) == (5, 2)
    backend, _ = _upload_cuda_backend(table, device=torch.device("cuda"), max_top_k=4, max_rows=2)
    backend.mark_ready()
    logits = torch.arange(32, dtype=torch.bfloat16, device="cuda").reshape(2, 16)
    metadata = ConstraintMetadata(
        torch.tensor([[1, 2, 0]] * 2, dtype=torch.int32, device="cuda"),
        torch.ones(2, device="cuda"),
        0,
        4,
        torch.arange(2, dtype=torch.int32, device="cuda"),
    )

    def output():
        return {
            "out_token_ids": torch.empty((2, 4), dtype=torch.int32, device="cuda"),
            "out_logprobs": torch.empty((2, 4), device="cuda"),
            "out_valid_mask": torch.empty((2, 4), dtype=torch.bool, device="cuda"),
            "out_valid_counts": torch.empty(2, dtype=torch.int32, device="cuda"),
        }

    expected, actual = output(), output()
    step = torch.zeros(1, dtype=torch.int32, device="cuda")
    for value in (0, 1, 2, 0):
        step.fill_(value)
        backend.select_out_unchecked(logits, metadata, **expected, device_step=step)
        backend.select_out_unchecked(
            logits, metadata, **actual, device_step=step, specialize_steps=True
        )
        for name in expected:
            torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)
    backend.close()


def _stage_tries(prefix1_degree=5, trie_count=2):
    from tests.constraints.test_multi_catalog import DIGEST, ToyTokenizer
    from vllm_gr.constraints.artifact_compiler import ConstraintTableArtifactCompiler
    from vllm_gr.constraints.json_compiler import compile_relations_json

    small = [(a, b, 7) for a in (1, 2, 3) for b in (2, 3)]
    large = [(a, b, c) for a in range(1, 10) for b in range(2, 2 + prefix1_degree) for c in (0, 1)]
    compiler = ConstraintTableArtifactCompiler(ToyTokenizer(), 16, tokenizer_digest=DIGEST)
    return compiler.compile_tries(
        [
            compile_relations_json([[str(token) for token in sid] for sid in source])
            for source in [small, large][-trie_count:]
        ]
    )


@pytest.mark.parametrize("allow_unstable", [False, True])
@pytest.mark.parametrize("k", [4, 1000])
def test_csr_next_states_follow_grouped_beams_across_graph_replays(allow_unstable, k):
    from vllm_gr.constraints.backend import ConstraintMetadata
    from vllm_gr.constraints.loader import _upload_cuda_backend

    # Two roots share (a, b) but allow different third tokens. W != K,
    # two children of the same parent survive, and the last lane is inactive.
    batch, width = 2, 3
    rows = batch * width
    backend, _ = _upload_cuda_backend(
        _stage_tries(),
        device=torch.device("cuda"),
        max_top_k=k,
        max_rows=rows,
        allow_unstable_topk=allow_unstable,
    )
    backend.mark_ready()
    logits = torch.arange(16, device="cuda", dtype=torch.bfloat16).repeat(rows, 1)
    roots = torch.arange(batch, device="cuda", dtype=torch.int32).repeat_interleave(width)
    prefixes = torch.zeros((rows, 3), device="cuda", dtype=torch.int32)
    first = torch.tensor([1, 2, 3] * batch, device="cuda", dtype=torch.int32)
    step = torch.ones(1, device="cuda", dtype=torch.int32)
    edges = torch.empty((batch, width, k), device="cuda", dtype=torch.int32)
    grouped = torch.empty((batch, width), device="cuda", dtype=torch.int32)
    metadata = ConstraintMetadata(prefixes, torch.ones(rows, device="cuda"), 0, k, roots)

    def outputs():
        return {
            "out_token_ids": torch.empty((rows, k), device="cuda", dtype=torch.int32),
            "out_logprobs": torch.empty((rows, k), device="cuda"),
            "out_valid_mask": torch.empty((rows, k), device="cuda", dtype=torch.bool),
            "out_valid_counts": torch.empty(rows, device="cuda", dtype=torch.int32),
        }

    actual, reference = outputs(), outputs()

    def compare():
        # This fixture has distinct scores. Realign unordered slots to
        # compare the captured row with the ordered prefix lookup.
        order = actual["out_logprobs"].argsort(dim=1, descending=True)
        for name, expected in reference.items():
            value = actual[name]
            if allow_unstable and name in ("out_token_ids", "out_logprobs"):
                value = value.gather(1, order)
            torch.testing.assert_close(value, expected, rtol=0, atol=0)

    def cached():
        backend.select_out_unchecked(
            logits,
            metadata,
            **actual,
            device_step=step,
            specialize_steps=True,
            state_buffers=(edges, grouped),
        )

    cached()
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cached()
    selections = (
        [[1, 0, -1], [k, k + 3, 2 * k + 2]],
        [[k, k + 1, 2 * k], [2, 3, 2 * k + 1]],
    )
    for iteration, indices in enumerate(selections):
        step.fill_(1)
        prefixes[:, 0] = first
        edges.fill_(-9)
        graph.replay()
        ids = actual["out_token_ids"]
        valid = actual["out_valid_mask"]
        keys = (roots[:, None].long() * 16 + first[:, None]) * 16 + ids
        expected = torch.searchsorted(backend.tables()[3], keys)
        assert torch.equal(edges.view(rows, k), torch.where(valid, expected, -1))
        backend.select_out_unchecked(logits, metadata, **reference, device_step=step)
        if allow_unstable and iteration == 0:
            assert not torch.equal(ids, reference["out_token_ids"])
        compare()

        grouped.copy_(torch.tensor(indices, device="cuda", dtype=torch.int32))
        flat = grouped.flatten()
        parents = roots * width + flat.clamp_min(0) // k
        prefixes[:, 0] = torch.where(flat >= 0, first[parents], -1)
        prefixes[:, 1] = ids[parents, flat.clamp_min(0) % k]
        step.fill_(2)
        backend.select_out_unchecked(logits, metadata, **reference, device_step=step)
        # The state path must not recover the edge by searching the token prefix.
        prefixes.fill_(-1)
        graph.replay()
        compare()
        logits.neg_()
    backend.close()


def test_wide_stage_warmup_covers_both_register_limits(monkeypatch):
    from dataclasses import replace

    import numpy as np

    from tests.constraints.test_table import make_table
    from vllm_gr.constraints.backend import ConstraintMetadata
    from vllm_gr.constraints.loader import _upload_cuda_backend
    from vllm_gr.ops.cuda.rec_constrained_topk import _stage_topk_kernel

    vocab = 4096
    ids = np.arange(vocab, dtype=np.int32)
    offsets = np.arange(vocab + 1, dtype=np.int32)
    table = make_table(
        first_token_ids=ids,
        prefix1_offsets=offsets,
        prefix1_values=ids,
        prefix1_pair_keys=ids.astype(np.int64) * (vocab + 1),
        prefix2_value_offsets=offsets,
        prefix2_values=ids,
    )
    table = replace(
        table,
        metadata=replace(
            table.metadata, vocab_size=vocab, max_prefix1_degree=1, max_prefix2_degree=1
        ),
    )
    backend, _ = _upload_cuda_backend(
        table, device=torch.device("cuda"), max_top_k=32, max_rows=128
    )
    backend.mark_ready()
    cache = _stage_topk_kernel.device_caches[torch.accelerator.current_device_index()][0]
    cache.clear()
    backend.warmup_stage_topk(torch.bfloat16)
    # Greedy reduction and one shared capacity for K=2..32, each with two register limits.
    assert len(cache) == 4

    def unexpected_compile(*args, **kwargs):
        pytest.fail("stage Top-K entered JIT compilation after wide-table warmup")

    monkeypatch.setattr(_stage_topk_kernel, "_do_compile", unexpected_compile)
    for rows, k in ((4, 1), (64, 2), (65, 7), (128, 32)):
        prefixes = torch.zeros((rows, 3), device="cuda", dtype=torch.int32)
        temperatures = torch.ones(rows, device="cuda")
        edges = torch.full((rows, k), -2, device="cuda", dtype=torch.int32)
        grouped = torch.arange(rows, device="cuda", dtype=torch.int32)[None, :] * k
        backend.select_out_unchecked(
            torch.zeros((rows, vocab), device="cuda", dtype=torch.bfloat16),
            ConstraintMetadata(prefixes, temperatures, 0, k),
            out_token_ids=torch.empty_like(edges),
            out_logprobs=torch.empty((rows, k), device="cuda"),
            out_valid_mask=torch.empty((rows, k), dtype=torch.bool, device="cuda"),
            out_valid_counts=torch.empty(rows, dtype=torch.int32, device="cuda"),
            device_step=torch.ones(1, device="cuda", dtype=torch.int32),
            specialize_steps=True,
            state_buffers=(edges, grouped),
        )
        assert (edges[:, 0] == 0).all()
        assert (edges[:, 1:] == -1).all()
    backend.close()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("trie_count,prefix1_degree,max_top_k", [(1, 5, 129), (2, 9, 1024)])
def test_stage_warmup_covers_request_variants(
    monkeypatch, dtype, trie_count, prefix1_degree, max_top_k
):
    from vllm_gr.constraints.backend import ConstraintMetadata
    from vllm_gr.constraints.loader import _upload_cuda_backend
    from vllm_gr.ops.cuda.rec_constrained_topk import _stage_topk_kernel

    backend, _ = _upload_cuda_backend(
        _stage_tries(prefix1_degree, trie_count),
        device=torch.device("cuda"),
        max_top_k=max_top_k,
        max_rows=4,
    )
    backend.mark_ready()
    # Start with no in-process specialization cache, even after another test
    # has used the same table capacities. Disk-cache hits still enter JIT.
    _stage_topk_kernel.device_caches[torch.accelerator.current_device_index()][0].clear()
    try:
        backend.warmup_stage_topk(dtype)

        def unexpected_compile(*args, **kwargs):
            pytest.fail("stage Top-K entered JIT compilation after backend warmup")

        monkeypatch.setattr(_stage_topk_kernel, "_do_compile", unexpected_compile)
        step = torch.zeros(1, dtype=torch.int32, device="cuda")
        # Non-power-of-two K, batch sizes and full/sliced vocabulary layouts
        # must reuse the variants warmed with one row and power-of-two K.
        for k in range(1, max_top_k + 1):
            rows = 1 if k % 2 else 4
            vocab = 16 if k % 2 else backend.vocab_slice[1]
            logits = torch.zeros((rows, vocab), dtype=dtype, device="cuda")
            metadata = ConstraintMetadata(
                torch.tensor([[1, 2, 0]] * rows, dtype=torch.int32, device="cuda"),
                torch.ones(rows, device="cuda"),
                0,
                k,
                torch.arange(rows, dtype=torch.int32, device="cuda") % trie_count,
            )
            outputs = {
                "out_token_ids": torch.empty((rows, k), dtype=torch.int32, device="cuda"),
                "out_logprobs": torch.empty((rows, k), device="cuda"),
                "out_valid_mask": torch.empty((rows, k), dtype=torch.bool, device="cuda"),
                "out_valid_counts": torch.empty(rows, dtype=torch.int32, device="cuda"),
            }
            for stage in (0, 1, 2):
                step.fill_(stage)
                backend.select_out_unchecked(
                    logits, metadata, **outputs, device_step=step, specialize_steps=True
                )
        torch.accelerator.synchronize()
    finally:
        backend.close()
