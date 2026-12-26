# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from benchmarks.qwen.beam_reference import reference_trace
from tests.constraints.test_table import make_table
from vllm_gr.constraints.table import validate_constraint_table

pytestmark = pytest.mark.cpu_test


class TestBeamReference:
    pytestmark = pytest.mark.l1

    def test_siblings_recompute_their_own_prefix_and_pay_the_full_denominator(self) -> None:
        prompt = (4, 5)
        probabilities = {
            (): [0.01, 0.45, 0.02, 0.50, 0.01, 0.01],
            (3,): [0.95, 0.01, 0.01, 0.01, 0.01, 0.01],
            (1,): [0.02, 0.02, 0.50, 0.02, 0.40, 0.04],
            (1, 2): [0.20, 0.10, 0.20, 0.20, 0.20, 0.10],
            (1, 4): [0.04, 0.04, 0.04, 0.80, 0.04, 0.04],
        }
        calls: list[tuple[int, ...]] = []

        def logits(ids: tuple[int, ...]) -> torch.Tensor:
            calls.append(ids)
            return torch.tensor(probabilities[ids[len(prompt) :]]).log()

        first, second, final = reference_trace(
            logits, prompt, vocab_size=6, width=2, table=make_table()
        )
        assert calls == [prompt + suffix for suffix in probabilities]
        assert [r.token_ids for r in first] == [(3,), (1,)]
        # The only legal child of 3 has probability 0.01. Renormalizing over
        # legal tokens would let it win and eliminate one of the two siblings.
        assert [(r.parent, r.token_ids) for r in second] == [(1, (1, 2)), (1, (1, 4))]
        assert [(r.parent, r.token_ids) for r in final] == [(1, (1, 4, 3)), (0, (1, 2, 0))]
        np.testing.assert_allclose(
            [r.logprob for step in (first, second, final) for r in step],
            np.log([0.50, 0.45, 0.50, 0.40, 0.80, 0.20]),
            atol=1e-6,
        )
        np.testing.assert_allclose(
            [r.cumulative_logprob for step in (first, second, final) for r in step],
            np.log([0.50, 0.45, 0.225, 0.18, 0.144, 0.045]),
            atol=1e-6,
        )

    def test_full_vocab_execution_order_differs_from_final_rank(self) -> None:
        probabilities = {
            (1,): [0.55, 0.45],
            (1, 0): [0.51, 0.49],
            (1, 1): [0.99, 0.01],
            (1, 0, 0): [0.90, 0.10],
            (1, 1, 0): [0.10, 0.90],
        }
        _, second, final = reference_trace(
            lambda ids: torch.tensor(probabilities[ids]).log(), (1,), vocab_size=2, width=2
        )
        assert [r.token_ids for r in second] == [(0, 0), (1, 0)]
        assert second[0].cumulative_logprob < second[1].cumulative_logprob
        assert [(r.parent, r.token_ids) for r in final] == [(1, (1, 0, 1)), (0, (0, 0, 0))]

    def test_sliced_window_keeps_global_ids_and_ignores_outside_logits(self) -> None:
        # Only path (1, 2, 4) is legal. Token 3 is inside the projection window.
        table = make_table(
            first_token_ids=np.array([1], dtype=np.int32),
            prefix1_offsets=np.array([0, 0, 1, 1, 1, 1, 1], dtype=np.int32),
            prefix1_values=np.array([2], dtype=np.int32),
            prefix1_pair_keys=np.array([8], dtype=np.int64),
            prefix2_value_offsets=np.array([0, 1], dtype=np.int32),
            prefix2_values=np.array([4], dtype=np.int32),
        )
        table = replace(
            table, metadata=replace(table.metadata, max_prefix1_degree=1, max_prefix2_degree=1)
        )
        validate_constraint_table(table)
        logits = torch.tensor([50.0, 0.0, 0.0, 0.0, 0.0, 50.0])
        trace = reference_trace(
            lambda _: logits, (5,), vocab_size=6, width=2, table=table, slice_head=True
        )
        assert [len(rows) for rows in trace] == [1, 1, 1]
        assert trace[-1][0].token_ids == (1, 2, 4)
        assert trace[-1][0].cumulative_logprob == pytest.approx(-3 * math.log(4))

    def test_one_step_greedy_breaks_ties_by_token_id(self) -> None:
        (final,) = reference_trace(lambda _: torch.zeros(4), (1,), vocab_size=4, width=1, steps=1)
        assert final[0].token_ids == (0,)
        assert final[0].cumulative_logprob == pytest.approx(-math.log(4))

    @pytest.mark.parametrize(  # type: ignore[misc]
        ("boost", "path"), [(0.0, (1, 2, 0)), (0.125, (3, 5, 1))]
    )
    def test_constrained_tie_at_width_one(self, boost: float, path: tuple[int, ...]) -> None:
        def logits(ids: tuple[int, ...]) -> torch.Tensor:
            values = torch.zeros(6)
            if len(ids) == 1:
                # Only IDs 1 and 3 are legal. A tie keeps the first table entry.
                values[3] = boost
            return values

        first, _, final = reference_trace(logits, (5,), vocab_size=6, width=1, table=make_table())
        assert first[0].token_ids == path[:1]
        assert first[0].logprob == pytest.approx(boost - math.log(5 + math.exp(boost)))
        assert final[0].token_ids == path

    def test_large_vocab_tail_preserves_cross_parent_rank(self) -> None:
        vocab_size = 248_320

        def logits(ids: tuple[int, ...]) -> torch.Tensor:
            values = torch.full((vocab_size,), -60.0, dtype=torch.bfloat16)
            values[0] = 0
            if len(ids) == 1:
                values[1] = -(2**-13)
            elif ids[-1] == 0:
                # Each tail term is tiny, but together they cost parent 0 the lead.
                values.zero_()
                values[0], values[1] = 17, 1
            else:
                values[1] = -4.625
            return values

        _, final = reference_trace(logits, (4,), vocab_size=vocab_size, width=2, steps=2)
        assert [(r.parent, r.token_ids) for r in final] == [(1, (1, 0)), (0, (0, 0))]
        tail = (vocab_size - 2) * math.exp(-17)
        assert final[1].logprob == pytest.approx(-math.log1p(math.exp(-16) + tail), abs=1e-7)

    def test_invalid_reference_inputs_fail_before_forward(self) -> None:
        def unexpected(ids: tuple[int, ...]) -> torch.Tensor:
            raise AssertionError(ids)

        with pytest.raises(ValueError, match="three steps"):
            reference_trace(unexpected, (1,), vocab_size=6, width=1, steps=2, table=make_table())
        with pytest.raises(ValueError, match="prompt"):
            reference_trace(unexpected, (6,), vocab_size=6, width=1)
        with pytest.raises(ValueError, match="slicing"):
            reference_trace(unexpected, (1,), vocab_size=6, width=1, slice_head=True)


class TestQwen35Cache:
    pytestmark = pytest.mark.l2

    def test_greedy_matches_cached_qwen35_on_cpu(self) -> None:
        qwen = pytest.importorskip("transformers.models.qwen3_5")
        config = qwen.Qwen3_5TextConfig(
            vocab_size=32,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            layer_types=["linear_attention", "full_attention"],
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_num_key_heads=1,
            linear_num_value_heads=2,
            pad_token_id=0,
            eos_token_id=None,
        )
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            model = qwen.Qwen3_5ForCausalLM(config).eval()

        def logits(ids: tuple[int, ...]) -> torch.Tensor:
            return model(input_ids=torch.tensor([ids]), use_cache=False).logits[0, -1]

        prompt = (4, 5, 6)
        with torch.inference_mode():
            trace = reference_trace(logits, prompt, vocab_size=config.vocab_size, width=1)
            cached = model.generate(
                input_ids=torch.tensor([prompt]),
                max_new_tokens=3,
                do_sample=False,
                use_cache=True,
                return_dict_in_generate=True,
                output_logits=True,
            )
        tokens = cached.sequences[0, len(prompt) :].tolist()
        assert list(trace[-1][0].token_ids) == tokens
        for (row,), scores, token in zip(trace, cached.logits, tokens, strict=True):
            expected = scores[0].float().log_softmax(0)[token].item()
            assert row.logprob == pytest.approx(expected, abs=1e-5)
