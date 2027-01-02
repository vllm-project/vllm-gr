# mypy: disable-error-code="no-untyped-def,no-untyped-call"
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Opt-in real-model smoke: random tiny Llama, no downloads or business data.

Run in a fresh process with VLLM_GR_RUN_MODEL_SMOKE=1 and
VLLM_ENABLE_V1_MULTIPROCESSING=0. This is execution correctness, not accuracy.
"""

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.getenv("VLLM_GR_RUN_MODEL_SMOKE") != "1" or not torch.cuda.is_available(),
    reason="opt-in CUDA model smoke",
)


def build_tiny_engine(tmp_path, *, capacity=4, dense_catalog=False, graph=True, widths=None):
    """Build a random tiny Llama and a matching CUDA Constraint Table engine."""
    from dataclasses import replace

    import numpy as np
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    from tests.constraints.test_table import make_table
    from vllm_gr.constraints.artifact import save_constraint_table_artifact
    from vllm_gr.entrypoints.gr import GRLLM

    torch.manual_seed(7)
    model_path = tmp_path / "model"
    LlamaForCausalLM(
        LlamaConfig(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=128,
        )
    ).save_pretrained(model_path)
    vocab = {f"tok{i}": i for i in range(127)}
    vocab["<|sid_begin|>"] = 127
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="tok0")),
        unk_token="tok0",
        bos_token="tok1",
        eos_token="tok2",
    )
    tokenizer.save_pretrained(model_path)
    original_table = make_table()
    table = make_table(
        metadata=replace(original_table.metadata, vocab_size=128, total_bytes=596),
        prefix1_offsets=np.pad(original_table.prefix1_offsets, (0, 122), mode="edge"),
        prefix1_pair_keys=np.asarray([130, 132, 389], dtype=np.int64),
    )
    if dense_catalog:
        # A full 16 x 16 x 16 catalog keeps irregular widths genuinely active.
        from vllm_gr.constraints.table import ConstraintTable, ConstraintTableMetadata

        degree = 16
        arrays = dict(
            first_token_ids=np.arange(degree, dtype=np.int32),
            prefix1_offsets=np.minimum(np.arange(129), degree).astype(np.int32) * degree,
            prefix1_values=np.tile(np.arange(degree, dtype=np.int32), degree),
            prefix1_pair_keys=np.asarray(
                [a * 128 + b for a in range(degree) for b in range(degree)], dtype=np.int64
            ),
            prefix2_value_offsets=np.arange(degree * degree + 1, dtype=np.int32) * degree,
            prefix2_values=np.tile(np.arange(degree, dtype=np.int32), degree * degree),
        )
        table = ConstraintTable(
            **arrays,
            metadata=ConstraintTableMetadata(
                format=table.metadata.format,
                artifact_digest=None,
                tokenizer_digest=table.metadata.tokenizer_digest,
                vocab_size=128,
                max_prefix1_degree=degree,
                max_prefix2_degree=degree,
                total_bytes=sum(a.nbytes for a in arrays.values()),
            ),
        )
    artifact = tmp_path / "table.safetensors"
    digest = save_constraint_table_artifact(table, artifact)
    if widths is None:
        widths = (capacity,) * 3
    else:
        capacity = max(widths)
    config = {
        "beam_graph_enabled": graph,
        "worker_decision": True,
        "beam_width": list(widths),
        "max_decode_steps": 3,
        "constraint_table": {
            "backend": "cuda",
            "max_top_k": capacity,
            "path": str(artifact),
            "format": "constraint_table_v1",
            "digests": {"artifact": digest, "tokenizer": table.metadata.tokenizer_digest},
        },
        "candidate_width": list(widths),
    }
    llm = GRLLM(
        model=str(model_path),
        dtype="float16",
        gr=config,
        enforce_eager=not graph,
        attention_config={"backend": "CUSTOM"},
        async_scheduling=True,
        enable_chunked_prefill=False,
        enable_prefix_caching=False,
        max_model_len=64,
        max_num_batched_tokens=128,
        max_num_seqs=max(16, 4 * capacity),
        max_logprobs=capacity,
        gpu_memory_utilization=0.1,
        # This tiny model needs little KV memory. A fixed budget avoids vLLM's
        # free-memory profiling across successive in-process engine lifetimes;
        # these tests exercise beam and graph behavior, not memory sizing.
        kv_cache_memory_bytes=256 * 1024**2,
        compilation_config={"mode": 0, "cudagraph_mode": "NONE"},
    )
    return llm, model_path


def test_tiny_model_dynamic_decode(tmp_path):
    from vllm.inputs import tokens_input

    from vllm_gr.sampling_params import BeamSearchParams

    llm, _ = build_tiny_engine(tmp_path)
    with llm:
        legal = {(1, 2, 0), (1, 2, 1), (1, 4, 3), (3, 5, 1), (3, 5, 4)}
        runner = (
            llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner
        )
        graph = runner._beam_decode_graph
        expected_shapes = (
            {(shape.batch_size, shape.beam_width) for shape in graph._bindings}
            if graph is not None
            else set()
        )
        prior_captures = (
            {
                shape: id(next(iter(entries.values())).cudagraph)
                for shape, entries in graph._registries.items()
                if entries
            }
            if graph is not None
            else {}
        )
        for batch in (1, 2, 4, 1):
            prompts = [tokens_input([1, 4, 2] + [3] * i) for i in range(batch)]
            for widths in ([4, 2, 1], [1, 3, 4], [3, 3, 2], [4, 4, 4]):
                params = BeamSearchParams(
                    beam_width=4,
                    dynamic_beam_widths=widths,
                    result_width=min(2, widths[-1]),
                    max_tokens=3,
                    ignore_eos=True,
                    temperature=0.0,
                )
                outputs = llm.beam_search(prompts, params, output_mode="full")
                graph = runner._beam_decode_graph
                expected_shapes.update((batch, width) for width in widths[:-1])
                assert {
                    (shape.batch_size, shape.beam_width) for shape in graph._bindings
                } == expected_shapes
                captures = {
                    shape: id(next(iter(entries.values())).cudagraph)
                    for shape, entries in graph._registries.items()
                    if entries
                }
                for shape, graph_id in prior_captures.items():
                    assert captures[shape] == graph_id
                prior_captures = captures
                repeated = llm.beam_search(prompts, params, output_mode="full")
                assert captures == {
                    shape: id(next(iter(entries.values())).cudagraph)
                    for shape, entries in graph._registries.items()
                    if entries
                }
                assert [[tuple(s.tokens) for s in out.sequences] for out in repeated] == [
                    [tuple(s.tokens) for s in out.sequences] for out in outputs
                ]
                assert len(outputs) == batch
                for output in outputs:
                    sequences = [tuple(sequence.tokens[-3:]) for sequence in output.sequences]
                    assert 1 <= len(sequences) <= params.result_width
                    assert len(set(sequences)) == len(sequences)
                    assert set(sequences) <= legal


@pytest.mark.l4
@pytest.mark.gpu_test
def test_tiny_model_iid_sampling(tmp_path):
    from transformers import LlamaForCausalLM
    from vllm.inputs import tokens_input

    from vllm_gr.sampling_params import BeamSearchParams

    legal = {(1, 2, 0), (1, 2, 1), (1, 4, 3), (3, 5, 1), (3, 5, 4)}
    prompt = [1, 4, 2]
    capacity = 24
    llm, model_path = build_tiny_engine(tmp_path, capacity=capacity, graph=False)
    with llm:
        # Compute an independent reference by running the entire prompt plus
        # each selected prefix through the original model, with no shared KV.
        reference = LlamaForCausalLM.from_pretrained(model_path).eval()
        prefix: tuple[int, ...] = ()
        with torch.no_grad():
            for step in range(3):
                allowed = sorted({s[step] for s in legal if s[:step] == prefix})
                logits = reference(torch.tensor([[*prompt, 127, *prefix]])).logits[0, -1]
                prefix += (allowed[logits[allowed].argmax().item()],)
        greedy = llm.sample_sids(prompt, capacity, top_k=1, seed=10)
        assert greedy.counts == {prefix: capacity}
        assert greedy.rows_per_stage == (1, 1, 1)
        result = llm.sample_sids(prompt, capacity, seed=41)
        assert sum(result.counts.values()) == capacity
        assert set(result.counts) <= legal
        assert result.rows_per_stage == (1, 2, 3)
        runner = (
            llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner
        )
        small = llm.sample_sids(prompt, 3, temperature=0.001, seed=41)
        assert sum(small.counts.values()) == 3
        assert runner._gr_gpu_stage_runner.iid.temperature == 0.001
        prompts = [prompt, [1, 3, 5]]
        bags = llm.sample_sids_batch(prompts, capacity, seed=41)
        assert len(bags) == 2
        state = runner._gr_gpu_stage_runner.iid
        # A full model forward per prefix independently checks branching and the
        # request-local suffix KV parent map for both users in the same batch.
        for member, history in enumerate(prompts):
            bag = bags[member]
            assert sum(bag.counts.values()) == capacity and set(bag.counts) <= legal
            expected: dict[tuple[int, ...], float] = {(): 0.0}
            with torch.no_grad():
                for step in range(3):
                    next_scores = {}
                    for parent, score in expected.items():
                        allowed = sorted({s[step] for s in legal if s[:step] == parent})
                        logits = reference(torch.tensor([[*history, 127, *parent]])).logits[0, -1]
                        for child, lp in zip(allowed, logits[allowed].log_softmax(0), strict=True):
                            next_scores[(*parent, child)] = score + lp.item()
                    expected = next_scores
            mask = state.members == member
            for sid, score in zip(
                state.sequence[mask].tolist(), state.scores[mask].tolist(), strict=True
            ):
                assert score == pytest.approx(expected[tuple(sid)], abs=0.005)
        # The in-process worker shares the caller's default dtype. Exercise all
        # three draws and the packed FP32 score payload under each default.
        previous = torch.get_default_dtype()
        try:
            for dtype in (torch.float32, torch.float16, torch.bfloat16, torch.float64):
                torch.set_default_dtype(dtype)
                assert bags == llm.sample_sids_batch(prompts, capacity, seed=41)
                assert runner._gr_gpu_stage_runner.iid.state.scores.dtype == torch.float32
        finally:
            torch.set_default_dtype(previous)
        # Switching between search policies must retire and replace their state.
        params = BeamSearchParams(
            beam_width=capacity, result_width=1, max_tokens=3, ignore_eos=True
        )
        output = llm.beam_search([tokens_input(prompt + [127])], params, output_mode="compact")
        assert output[0].sequences[0].token_ids in legal
        assert llm.sample_sids(prompt, capacity, seed=41) == result


@pytest.mark.l4
@pytest.mark.gpu_test
def test_tiny_model_iid_dynamic_beam_switch(tmp_path):
    from vllm.inputs import tokens_input

    from vllm_gr.sampling_params import BeamSearchParams

    # Both policies inherit the same admitted schedule. Only IID's live rows vary.
    widths = (2, 3, 4)
    prompts = [[1, 4, 2], [1, 3, 5]]
    llm, _ = build_tiny_engine(tmp_path, graph=False, widths=widths)
    with llm:
        runner = (
            llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner
        )

        def ranked():
            params = BeamSearchParams(
                beam_width=max(widths), result_width=widths[-1], max_tokens=3, ignore_eos=True
            )
            outputs = llm.beam_search(
                [tokens_input(prompt + [127]) for prompt in prompts], params, output_mode="compact"
            )
            assert len(outputs) == len(prompts)
            assert all(len(output.sequences) == widths[-1] for output in outputs)
            return [
                [(seq.token_ids, seq.cumulative_logprob) for seq in output.sequences]
                for output in outputs
            ]

        reference = ranked()
        reference_runner = runner._gr_gpu_stage_runner
        first = llm.sample_sids_batch(prompts, widths[-1], seed=41)
        assert len(first) == len(prompts)
        assert all(sum(bag.counts.values()) == widths[-1] for bag in first)
        iid_runner = runner._gr_gpu_stage_runner
        assert iid_runner is not reference_runner
        assert iid_runner.beam.layout.dynamic_beam_widths == widths
        assert iid_runner.iid is not None and iid_runner.iid is iid_runner.dynamic
        # Same-policy requests can reuse this adapter. Switching must replace it.
        assert llm.sample_sids_batch(prompts, widths[-1], seed=41) == first
        assert runner._gr_gpu_stage_runner is iid_runner

        assert ranked() == reference
        beam_runner = runner._gr_gpu_stage_runner
        assert beam_runner is not iid_runner
        assert beam_runner.beam.layout.dynamic_beam_widths == widths
        assert beam_runner.dynamic is not None and beam_runner.iid is None

        assert llm.sample_sids_batch(prompts, widths[-1], seed=41) == first
        assert runner._gr_gpu_stage_runner is not beam_runner
