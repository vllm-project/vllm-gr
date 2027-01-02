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
