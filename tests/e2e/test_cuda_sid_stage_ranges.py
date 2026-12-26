# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch

from vllm_gr.platforms import get_current_gr_platform

pytestmark = [pytest.mark.gpu_test, pytest.mark.l3, pytest.mark.slow]


class SIDStageDecodeProbe:
    """Count completed Decode forwards after model and graph initialization."""

    model_runner: Any
    _sid_decode_probes: ExitStack
    _sid_decode_counts: dict[str, int]

    def sid_stage_probe_start(self) -> None:
        from vllm_gr.v1.worker.cuda.beam_decode_graph import BeamDecodeGraph
        from vllm_gr.v1.worker.cuda.gpu_beam_stage_runner import GPUBeamStageRunner

        runner = self.model_runner
        counts = self._sid_decode_counts = {"eager": 0, "replay": 0}

        def observe(original: Callable[[Any], Any], name: str) -> Callable[[Any], Any]:
            def forward(owner: Any) -> Any:
                result = original(owner)
                if owner.worker is runner:
                    counts[name] += 1
                return result

            return forward

        with ExitStack() as probes:
            probes.enter_context(
                patch.object(BeamDecodeGraph, "replay", observe(BeamDecodeGraph.replay, "replay"))
            )
            probes.enter_context(
                patch.object(
                    GPUBeamStageRunner, "_forward", observe(GPUBeamStageRunner._forward, "eager")
                )
            )
            self._sid_decode_probes = probes.pop_all()

    def sid_stage_probe_stop(self) -> dict[str, int]:
        self._sid_decode_probes.close()
        return self._sid_decode_counts


@pytest.mark.parametrize("enforce_eager", [True, False])  # type: ignore[misc]
@pytest.mark.parametrize("explicit_ranges", [True, False])  # type: ignore[misc]
def test_cuda_sid_beam_matches_masked_reference(
    tmp_path: Path, enforce_eager: bool, explicit_ranges: bool
) -> None:
    if not torch.cuda.is_available() or get_current_gr_platform().backend_id != "cuda":
        pytest.skip("requires CUDA ModelRunner V2")
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from vllm import SamplingParams

    from examples.online_serving.grpc.prepare_model import prepare_beam_inputs
    from vllm_gr import GRLLM
    from vllm_gr.sampling_params import BeamSearchParams

    model_path, _ = prepare_beam_inputs(tmp_path)
    # The three-stage case uses a wider score gap at the final Beam cutoff.
    torch.manual_seed(7 if explicit_ranges else 9)
    model = (
        Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=128,
                hidden_size=256,
                intermediate_size=512,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=128,
                max_position_embeddings=128,
                bos_token_id=1,
                eos_token_id=2,
                pad_token_id=0,
                tie_word_embeddings=True,
            )
        )
        .eval()
        .to(dtype=torch.bfloat16)
    )
    model.save_pretrained(model_path)
    prompt = [7, 11, 17, 19]
    ranges = [(40, 47), (20, 28), (80, 89), (100, 110)]
    if not explicit_ranges:
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel

        ranges = ranges[:3]
        path = str(model_path / "tokenizer.json")
        tokenizer = Tokenizer.from_file(path)
        vocab = {f"tok{i}": i for i in range(128)}
        for family, (start, end) in zip("abc", ranges, strict=True):
            for index, token_id in enumerate(range(start, end)):
                del vocab[f"tok{token_id}"]
                vocab[f"<s_{family}_{index}>"] = token_id
        tokenizer.model = WordLevel(vocab, unk_token="tok0")
        tokenizer.save(path)
    width = 4
    temperature = 0.8
    masked_token_id = 30  # Outside every SID stage.
    beams: list[tuple[list[int], float]] = [([], 0.0)]
    model.cuda()
    with torch.inference_mode():
        native_logits = model(torch.tensor([prompt], device="cuda")).logits[0, -1]
        native_logits[masked_token_id] = -torch.inf
        native_id = int(native_logits.argmax())
        for start, end in ranges:
            tokens = torch.tensor([prompt + ids for ids, _ in beams], device="cuda")
            logits = model(tokens, use_cache=False).logits[:, -1].float().div_(temperature)
            logits[:, :start] = logits[:, end:] = -torch.inf
            scores, indices = torch.log_softmax(logits, dim=-1).topk(width, dim=-1)
            candidates = [
                (prefix + [token], score + token_score)
                for (prefix, score), row_scores, row_ids in zip(
                    beams, scores.tolist(), indices.tolist()
                )
                for token, token_score in zip(row_ids, row_scores)
            ]
            beams = sorted(candidates, key=lambda item: (-item[1], item[0]))[:width]
    del model

    gr = {
        "beam_width": [width] * len(ranges),
        "candidate_width": [width] * len(ranges),
        "beam_batch_sizes": [1],
        "max_decode_steps": len(ranges),
        "constraint_mode": "none",
        "sid_stage_vocab": True,
        "worker_decision": True,
        "sid_stage_ranges": [list(span) for span in ranges] if explicit_ranges else None,
        "beam_graph_enabled": not enforce_eager,
        "prefill_graph_enabled": False,
    }
    with GRLLM(
        model=str(model_path),
        dtype="bfloat16",
        gr=gr,  # CUDA SID stage selection supplies Beam Attention.
        masked_token_ids=[masked_token_id],
        async_scheduling=True,
        enable_chunked_prefill=False,
        enable_prefix_caching=False,
        gpu_memory_utilization=0.12,
        max_model_len=128,
        max_num_batched_tokens=128,
        enforce_eager=enforce_eager,
        worker_extension_cls="tests.e2e.test_cuda_sid_stage_ranges.SIDStageDecodeProbe",
    ) as llm:
        llm.collective_rpc("sid_stage_probe_start", timeout=30)
        try:
            outputs = llm.beam_search(
                [{"prompt_token_ids": prompt}],
                BeamSearchParams(
                    beam_width=width,
                    max_tokens=len(ranges),
                    temperature=temperature,
                    ignore_eos=True,
                ),
                output_mode="compact",
            )
        finally:
            decode_counts = llm.collective_rpc("sid_stage_probe_stop", timeout=30)

        generation = llm.generate(
            [{"prompt_token_ids": prompt}],
            SamplingParams(temperature=0, max_tokens=1, ignore_eos=True),
            use_tqdm=False,
        )

    assert decode_counts == [
        {"eager": len(ranges) - 1, "replay": 0}
        if enforce_eager
        else {"eager": 0, "replay": len(ranges) - 1}
    ]
    assert not ranges[0][0] <= native_id < ranges[0][1]
    assert list(generation[0].outputs[0].token_ids) == [native_id]
    sequences = outputs[0].sequences
    assert len(sequences) == width
    scores = [s.cumulative_logprob for s in sequences]
    assert scores == sorted(scores, reverse=True)
    actual = {tuple(s.token_ids): s.cumulative_logprob for s in sequences}
    expected = {tuple(ids): score for ids, score in beams}
    assert actual.keys() == expected.keys()
    assert actual == pytest.approx(expected, abs=0.035)
