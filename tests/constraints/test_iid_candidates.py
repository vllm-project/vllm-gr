# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"

from dataclasses import replace

import pytest
import torch

from vllm_gr.constraints.validity import constraint_prefix_ranges

pytestmark = pytest.mark.cpu_test


@pytest.mark.l1
def test_iid_prefix_ranges_reject_invalid_roots_and_missing_pairs() -> None:
    # V=3. Root 0 has pairs (1, 0), (1, 2). Root 1 has only (1, 0).
    offsets = torch.tensor([0, 0, 2, 2, 2, 3, 3])
    pairs = torch.tensor([3, 5, 12])
    ends = torch.tensor([0, 1, 2, 4])
    roots = torch.tensor([0, 1, 0, 1, -1, 2, 0])
    prefixes = torch.tensor([[1, 0], [1, 0], [1, 1], [2, 2], [1, 0], [1, 0], [4, 0]])
    for step, expected in ((1, [2, 1, 2, 0, 0, 0, 0]), (2, [1, 2, 0, 0, 0, 0, 0])):
        _, counts = constraint_prefix_ranges(
            prefixes, offsets, pairs, ends, current_step=step, vocab_size=3, trie_ids=roots
        )
        assert counts.tolist() == expected
    _, counts = constraint_prefix_ranges(
        prefixes, offsets, pairs[:0], ends[:1], current_step=2, vocab_size=3, trie_ids=roots
    )
    assert not counts.any()


@pytest.mark.l1
def test_empty_trie_is_rejected_before_iid_sampling() -> None:
    from tests.constraints.test_multi_catalog import make_tries
    from vllm_gr.constraints.table import validate_constraint_table

    table = make_tries()
    offsets = table.root_offsets.copy()
    offsets[1] = 0
    with pytest.raises(ValueError, match="non-empty and strictly increasing per root"):
        validate_constraint_table(replace(table, first_token_offsets=offsets))


@pytest.mark.l1
def test_iid_candidates_require_ready_backend() -> None:
    from tests.constraints.test_multi_catalog import make_tries
    from vllm_gr.constraints.loader import _upload_cuda_backend

    backend, _ = _upload_cuda_backend(
        make_tries(), device=torch.device("cpu"), max_top_k=4, max_rows=1
    )
    row = torch.tensor([0])
    prefixes = torch.tensor([[1, 2, 0]])
    with pytest.raises(RuntimeError, match="not ready"):
        backend.iid_candidates(torch.zeros(1, 6), prefixes, 0, row, live_rows=row)
    backend.mark_ready()
    with pytest.raises(ValueError, match="vocabulary window"):
        backend.iid_candidates(torch.zeros(1, 5), prefixes, 0, row, live_rows=row)
    with pytest.raises(ValueError, match="one prefix"):
        backend.iid_candidates(torch.zeros(1, 6), prefixes[:, :1], 2, row, live_rows=row)
    with pytest.raises(ValueError, match="trie ID per prefix"):
        backend.iid_candidates(torch.zeros(1, 6), prefixes, 0, row[:0], live_rows=row)
    backend.close()
    with pytest.raises(RuntimeError, match="not ready"):
        backend.iid_candidates(torch.zeros(1, 6), prefixes, 0, row, live_rows=row)


@pytest.mark.l1
def test_missing_iid_prefix_has_no_valid_children() -> None:
    from tests.constraints.test_multi_catalog import make_tries
    from vllm_gr.constraints.loader import _upload_cuda_backend

    backend, _ = _upload_cuda_backend(
        make_tries(), device=torch.device("cpu"), max_top_k=4, max_rows=3
    )
    backend.mark_ready()
    # The first query falls between pairs, the second beyond the table.
    # The last query hits a real pair in the same batch.
    prefixes = torch.tensor([[1, 3, 0], [5, 5, 0], [1, 2, 0]])
    ids, scores = backend.iid_candidates(
        torch.zeros(3, 6), prefixes, 2, torch.tensor([0, 1, 1]), live_rows=torch.arange(3)
    )
    assert scores[:2].isneginf().all()
    assert ids[2, scores[2].isfinite()].tolist() == [5]


def _check_mixed_width_catalog(device: torch.device) -> None:
    from tests.constraints.test_multi_catalog import DIGEST, SIDS, ToyTokenizer
    from vllm_gr.constraints.artifact_compiler import ConstraintTableArtifactCompiler
    from vllm_gr.constraints.json_compiler import compile_relations_json
    from vllm_gr.constraints.loader import _upload_cuda_backend

    # Shift the example SIDs to create a vocabulary window with a nonzero offset.
    compiler = ConstraintTableArtifactCompiler(ToyTokenizer(), 10, tokenizer_digest=DIGEST)
    documents = [
        compile_relations_json([[str(token + 2) for token in sid] for sid in source])
        for source in SIDS
    ]
    backend, _ = _upload_cuda_backend(
        compiler.compile_tries(documents), device=device, max_top_k=4, max_rows=4
    )
    backend.mark_ready()
    assert backend.projected_vocab_window == (2, 6)
    # Request 0 has one live prefix, request 1 has two. Row 1 is padding.
    live_rows = torch.tensor([0, 2, 3], device=device)
    roots = torch.tensor([1, 0, 0], device=device)
    paths = [(1, 2), (1, 2), (3, 5)]
    prefixes = torch.tensor(paths, device=device, dtype=torch.int32) + 2
    logits = torch.arange(40, dtype=torch.float16, device=device).view(4, 10)
    logits[1] = torch.nan
    for step in range(3):
        for window in (logits, logits[:, 2:8]):
            ids, scores = backend.iid_candidates(window, prefixes, step, roots, live_rows=live_rows)
            for i, (row, trie) in enumerate(((0, 1), (2, 0), (3, 0))):
                expected = {sid[step] + 2 for sid in SIDS[trie] if sid[:step] == paths[i][:step]}
                valid = scores[i].isfinite()
                assert set(ids[i, valid].tolist()) == expected
                assert torch.equal(scores[i, valid], logits[row, ids[i, valid]].float())
                assert scores[i, ~valid].isneginf().all()
    # A negative index would otherwise read the last user's logits.
    invalid_rows = torch.tensor([-1, len(logits), 3], device=device)
    _, scores = backend.iid_candidates(logits, prefixes, 0, roots, live_rows=invalid_rows)
    assert scores[:2].isneginf().all()
    assert scores[2].isfinite().any()
    # Invalid selectors must not address another request's root or CSR range.
    invalid_roots = torch.tensor([-1, 2, 0], device=device)
    for step in range(3):
        _, scores = backend.iid_candidates(
            logits, prefixes, step, invalid_roots, live_rows=live_rows
        )
        assert scores[:2].isneginf().all()
        assert scores[2].isfinite().any()


@pytest.mark.l1
def test_iid_catalog_masking_and_sliced_logits() -> None:
    _check_mixed_width_catalog(torch.device("cpu"))


@pytest.mark.l2
@pytest.mark.gpu_test
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_iid_catalog_gathers_each_members_trie() -> None:
    _check_mixed_width_catalog(torch.device("cuda"))


def _check_three_steps(device: torch.device, multi_trie: bool) -> None:
    from tests.constraints.test_multi_catalog import SIDS, make_tries
    from tests.constraints.test_table import make_table
    from vllm_gr.constraints.loader import _upload_cuda_backend
    from vllm_gr.ops.iid_sampling import draw_children, sanitize_logits

    table = make_tries() if multi_trie else make_table()
    backend, _ = _upload_cuda_backend(table, device=device, max_top_k=4, max_rows=8)
    backend.mark_ready()
    histories = torch.arange(2, device=device)
    roots = histories if multi_trie else torch.zeros_like(histories)
    prefixes = torch.zeros((2, 3), dtype=torch.int32, device=device)
    counts = torch.full((2,), 128, device=device)
    generator = torch.Generator(device=device).manual_seed(42)
    for step in range(3):
        rows = torch.arange(len(prefixes), device=device)
        logits = torch.zeros((len(prefixes), 6), device=device)
        # Both histories reach (1, 2). The second has no other two-token prefix.
        # The first also reaches (3, 5), so its two parents can emit the same token.
        if step == 0:
            logits[1, 3:] = -torch.inf
        elif step == 1:
            logits[:, 4] = -torch.inf
        ids, logits = backend.iid_candidates(
            logits, prefixes, step, roots[histories], live_rows=rows
        )
        safe, bad = sanitize_logits(logits)
        assert not bad.any()
        parents, tokens, children, logprobs = draw_children(
            ids, safe, counts, 256, 1.0, 0, 1.0, generator
        )
        assert torch.equal(torch.zeros_like(counts).scatter_add_(0, parents, children), counts)
        assert logprobs.isfinite().all()
        prefixes = prefixes[parents]
        prefixes[:, step] = tokens
        histories, counts = histories[parents], children
        assert counts[histories == 0].sum() == counts[histories == 1].sum() == 128
    first = prefixes[histories == 0].tolist()
    assert {tuple(sid) for sid in first} == {sid for sid in SIDS[0] if sid[1] != 4}
    if multi_trie:
        assert prefixes[histories == 1].tolist() == [[1, 2, 5]]
        assert counts[histories == 1].tolist() == [128]
    else:
        assert prefixes[histories == 1].tolist() == [[1, 2, 0], [1, 2, 1]]


@pytest.mark.l1
@pytest.mark.parametrize("multi_trie", [False, True])
def test_iid_three_step_counts_and_catalogs(multi_trie: bool) -> None:
    _check_three_steps(torch.device("cpu"), multi_trie)


@pytest.mark.l2
@pytest.mark.gpu_test
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("multi_trie", [False, True])
def test_cuda_iid_three_step_counts_and_catalogs(multi_trie: bool) -> None:
    _check_three_steps(torch.device("cuda"), multi_trie)
