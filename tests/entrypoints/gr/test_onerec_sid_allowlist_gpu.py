# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""OneRec end-to-end checks, including an independent Beam search on real logits."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
import torch

from examples.offline_inference.beam_search.onerec_sid_allowlist import (
    BEGIN,
    END,
    WIDTH,
    catalogs,
    engine,
    materialize,
    params,
    prompts,
)
from vllm_gr.constraints.backend import ConstraintMetadata
from vllm_gr.constraints.cuda_backend import CUDAConstraintBackend
from vllm_gr.constraints.sid_allowlist import PackedSIDs, Sid

pytestmark = [pytest.mark.gpu_test, pytest.mark.slow, pytest.mark.model_test]
Trace = list[tuple[torch.Tensor, torch.Tensor, int]]


def _reference(trace: Trace, tokenizer: Any, roots: list[list[Sid]], outputs: list[Any]) -> None:
    """Recompute the three whole-window normalizers and legal expansions on CPU."""
    assert len(trace) == 3
    changed_parents = False
    worst_error = 0.0
    for index, (group, output) in enumerate(zip(roots, outputs, strict=True)):
        legal = {
            tuple(tokenizer.convert_tokens_to_ids([f"<s_a_{a}>", f"<s_b_{b}>", f"<s_c_{c}>"]))
            for a, b, c in group
        }
        scores: dict[tuple[int, ...], float] = {(): 0.0}
        for step, (prefixes, logits, offset) in enumerate(trace):
            width = 1 if step == 0 else WIDTH
            rows = range(index * width, (index + 1) * width)
            by_prefix = {tuple(prefixes[r, :step].tolist()): r for r in rows}
            assert scores.keys() == by_prefix.keys()
            expansions = {}
            for prefix, score in scores.items():
                logprobs = torch.log_softmax(logits[by_prefix[prefix]].double(), dim=-1)
                for token in sorted({sid[step] for sid in legal if sid[:step] == prefix}):
                    expansions[prefix + (token,)] = score + float(logprobs[token - offset])
            ranked = sorted(expansions, key=lambda path: -expansions[path])[:WIDTH]
            if step and [path[:-1] for path in ranked] != list(scores):
                changed_parents = True
            scores = {path: expansions[path] for path in ranked}

        assert [tuple(s.tokens[-4:-1]) for s in output.sequences] == list(scores)
        for seq, expected in zip(output.sequences, scores.values(), strict=True):
            assert seq.tokens[-5] == tokenizer.convert_tokens_to_ids(BEGIN)
            assert seq.tokens[-1] == tokenizer.convert_tokens_to_ids(END)
            worst_error = max(worst_error, abs(seq.cum_logprob - expected))
            assert seq.cum_logprob == pytest.approx(expected, abs=2e-5)
    assert changed_parents
    print(f"independent reference: {len(roots)} prompts, max absolute error {worst_error:.8g}")


@pytest.mark.l3  # type: ignore[misc]
@pytest.mark.timeout(600)  # type: ignore[misc]
@pytest.mark.parametrize("decode_graph", [False, True], ids=["eager", "graph"])  # type: ignore[misc]
def test_onerec_sid_allowlist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, decode_graph: bool
) -> None:
    model = os.environ.get("VLLM_GR_TEST_MODEL", "OpenOneRec/OneRec-1.7B")
    if not model or not torch.cuda.is_available():
        pytest.skip("requires CUDA and OneRec-1.7B")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    roots = catalogs()
    batch = prompts()
    with engine(
        Path(model), tmp_path / "startup.safetensors", roots, decode_graph=decode_graph
    ) as llm:
        settings = params()
        baseline = llm.beam_search(batch, settings, trie_ids=[0, 1, 2, 3])
        trace: Trace = []
        select = CUDAConstraintBackend.select_out_unchecked

        def observe(
            backend: CUDAConstraintBackend,
            logits: torch.Tensor,
            metadata: ConstraintMetadata,
            **kwargs: Any,
        ) -> None:
            start, size = backend.projected_vocab_window
            assert logits.size(1) == size
            trace.append((metadata.prefix_token_ids.cpu(), logits.cpu(), start))
            select(backend, logits, metadata, **kwargs)

        from vllm_gr.v1.worker.cuda.beam_decode_graph import BeamDecodeGraph

        replays = []
        replay = BeamDecodeGraph.replay

        def observe_replay(graph: BeamDecodeGraph) -> torch.Tensor:
            replays.append(graph.signature)
            return replay(graph)

        current = llm.beam_search(batch, settings, allowed_sids=roots)
        assert materialize(current) == materialize(baseline)
        with monkeypatch.context() as probe:
            probe.setattr(BeamDecodeGraph, "replay", observe_replay)
            probe.setattr(CUDAConstraintBackend, "select_out_unchecked", observe)
            dynamic = llm.beam_search(batch, settings, allowed_sids=PackedSIDs.from_lists(roots))
        print(f"packed model decode replays={len(replays)}")
        assert len(replays) == (2 if decode_graph else 0)
        assert materialize(dynamic) == materialize(baseline)
        _reference(trace, llm.get_tokenizer(), roots, dynamic)

        # The two triples are absent from every static root. Reuse the same
        # prompts and the same worker slots while switching the last token.
        shared = [(8191, 777, 1234), (8191, 777, 5678)]
        tokenizer = llm.get_tokenizer()
        for left, right in (shared, shared[::-1]):
            result = llm.beam_search(
                batch[:2], settings, allowed_sids=PackedSIDs.from_lists([[left, left], [right]])
            )
            for output, (a, b, c) in zip(result, (left, right), strict=True):
                expected = tokenizer.convert_tokens_to_ids(
                    [f"<s_a_{a}>", f"<s_b_{b}>", f"<s_c_{c}>"]
                )
                assert [seq.tokens[-4:-1] for seq in output.sequences] == [expected]

        # Compare the same prompt and root in isolation, then reverse roots
        # across the existing batch. Model numerics may vary across shapes.
        for i, prompt in enumerate(batch):
            single = llm.beam_search(
                [prompt], settings, allowed_sids=PackedSIDs.from_lists([roots[i]])
            )
            static = llm.beam_search([prompt], settings, trie_ids=[i])
            assert materialize(single) == materialize(static)
            alone = {tuple(s.tokens): s.cum_logprob for s in single[0].sequences}
            mixed = {tuple(s.tokens): s.cum_logprob for s in baseline[i].sequences}
            shared_ids = alone.keys() & mixed.keys()
            delta = max((abs(alone[k] - mixed[k]) for k in shared_ids), default=None)
            print(f"prompt={i} single vs mixed shared={len(shared_ids)} max_delta={delta}")
        for ids in ([3], [1, 0], [3, 2, 1, 0]):
            static = llm.beam_search(batch[: len(ids)], settings, trie_ids=ids)
            result = llm.beam_search(
                batch[: len(ids)],
                settings,
                allowed_sids=PackedSIDs.from_lists([roots[i] for i in ids]),
            )
            assert materialize(static) == materialize(result)
        for bad in ([[], roots[1]], [[(1, 2, 8192)], roots[1]], [roots[1]]):
            with pytest.raises(ValueError):
                llm.beam_search(batch[:2], settings, allowed_sids=bad)
        with pytest.raises(ValueError, match="no trie_ids"):
            llm.beam_search(batch, settings, trie_ids=[0, 1, 2, 3], allowed_sids=roots)
        with pytest.raises(ValueError, match="root capacity"):
            llm.beam_search(batch * 2, settings, allowed_sids=roots * 2)
        assert not llm.llm_engine.has_unfinished_requests()
        restored = llm.beam_search(batch, settings, trie_ids=[0, 1, 2, 3])
        assert materialize(restored) == materialize(baseline)
