# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check every child of a 4 -> 16 -> 8 Qwen3.5-0.8B graph against private CANN states."""

from __future__ import annotations

import os
import random
import sys
from itertools import product
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch

from tests.ascend import qwen35_model as qwen
from tests.ascend.qwen35_model import PROMPT_TOKENS
from tests.ascend.test_qwen35_gdn_delta_npu import _native as native_gdn

pytestmark = [pytest.mark.l3, pytest.mark.npu_test, pytest.mark.model_test]

_WIDTHS = [4, 16, 8]
_TOP_K = [4, 4, 4]


def _compile_table(model: str, directory: Path) -> dict[str, Any]:
    from transformers import AutoConfig, AutoTokenizer

    from vllm_gr.constraints.artifact import save_constraint_table_artifact
    from vllm_gr.constraints.artifact_compiler import ConstraintTableArtifactCompiler
    from vllm_gr.constraints.json_compiler import compile_relations_json
    from vllm_gr.constraints.tokenizer_digest import compute_tokenizer_digest

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    config = AutoConfig.from_pretrained(model, local_files_only=True)
    vocab_size = getattr(config, "text_config", config).vocab_size
    digest = compute_tokenizer_digest(tokenizer)
    paths = product(range(15, 35), range(15, 19), range(19, 23))
    triples = [tokenizer.convert_ids_to_tokens(list(path)) for path in paths]
    table = ConstraintTableArtifactCompiler(tokenizer, vocab_size, tokenizer_digest=digest).compile(
        compile_relations_json(triples)
    )
    path = directory / "expand.safetensors"
    checksum = save_constraint_table_artifact(table, path)
    return {
        "path": str(path),
        "format": "constraint_table_v1",
        "backend": "platform",
        "max_top_k": max(_WIDTHS),
        "digests": {"tokenizer": digest, "artifact": checksum},
    }


def _parents(paths: dict[int, list[list[int]]]) -> list[int]:
    # Recover the D1 row from the actual prefix tokens, independently of the
    # runner's parent indices and of any physical grouping of the siblings.
    first, children = paths[0], paths[1]
    assert len(first) == 4
    owners = {token: i for i, (token,) in enumerate(first)}
    assert len(owners) == 4 and set(owners) <= set(range(15, 35))
    assert len(children) == 16
    assert {tuple(row) for row in children} == set(product(owners, range(15, 19)))
    return [owners[prefix] for prefix, _ in children]


@torch.inference_mode()  # type: ignore[misc]
def _check_layer(trace: dict[int, dict[str, Any]], owners: list[int]) -> None:
    from cann_ops_transformer.ops import causal_conv1d_update

    history = trace[0]["root_history"]
    state = trace[0]["root_state"]
    assert history.shape == (1, 3, 6144) and state.shape == (1, 16, 128, 128)
    for step, parents in enumerate(([0] * 4, owners)):
        row = trace[step]
        n = len(parents)
        assert row["parents"].cpu().tolist() == parents
        # Make genuinely private copies. CANN mutates both banks in place.
        history = torch.stack([history[i] for i in parents])
        state = torch.stack([state[i] for i in parents])
        torch.testing.assert_close(row["past"].cpu(), history.cpu(), rtol=0, atol=0)
        conv = causal_conv1d_update(
            row["mixed"].contiguous().view(n, 1, -1),
            history,
            row["weight"].contiguous(),
            activation="silu",
            max_query_len=1,
            null_block_id=-1,
        )
        torch.testing.assert_close(row["conv"].cpu(), conv.reshape(n, -1).cpu(), rtol=0, atol=0)
        torch.testing.assert_close(row["updated"].cpu(), history.cpu(), rtol=0, atol=0)
        inputs = tuple(t.contiguous() for t in row["qkvgb"])
        assert inputs[0].shape[-1] == 128
        expected = native_gdn(inputs, state)
        torch.testing.assert_close(row["output"].cpu(), expected.cpu(), rtol=0, atol=0)


def _run(directory: Path, graph: bool) -> dict[str, Any]:
    from vllm_gr import GRLLM
    from vllm_gr.platforms.npu.beam_runner import AscendBeamExecution
    from vllm_gr.platforms.npu.qwen35 import model as decoder
    from vllm_gr.sampling_params import BeamSearchParams

    directory.mkdir(parents=True, exist_ok=True)
    model = os.environ[qwen.MODEL]
    options = qwen.model_options(_WIDTHS, _TOP_K, _compile_table(model, directory), graph=graph)
    traces: dict[int, dict[int, dict[str, Any]]] = {}
    paths: dict[int, list[list[int]]] = {}
    decode = AscendBeamExecution._decode
    forward = decoder.AscendGDN.forward
    four_tap = decoder.four_tap

    def observe_paths(execution: Any, frame: Any, metadata: Any, view: Any) -> Any:
        beams = execution.beams
        assert beams.valid_mask.all().item()
        paths[metadata.decode_step] = beams.sequences[0].cpu().tolist()
        return decode(execution, frame, metadata, view)

    def observe_layer(layer: Any, hidden_states: torch.Tensor) -> Any:
        stage = layer.delta_step
        if stage is None:
            return forward(layer, hidden_states)
        # The last call for each stage is the capture after warmup. Clone on
        # device inside the graph so replay updates the observed tensors too.
        row: dict[str, Any] = {}
        traces.setdefault(id(layer), {})[stage] = row
        if stage == 0:
            row["root_history"] = layer.state[0].clone()
            row["root_state"] = layer.state[1].clone()
        delta = layer.delta_decode

        def capture_conv(x: Any, weight: Any, past: Any, **kwargs: Any) -> Any:
            row.update(mixed=x.clone(), weight=weight.clone(), past=past.clone())
            result, updated = four_tap(x, weight, past, **kwargs)
            row.update(conv=result.clone(), updated=updated.clone())
            return result, updated

        def capture_delta(*args: Any, **kwargs: Any) -> Any:
            row["qkvgb"] = tuple(t.clone() for t in args[:5])
            row["parents"] = args[6].clone()
            output, record = delta(*args, **kwargs)
            row["output"] = output.clone()
            return output, record

        with (
            patch.object(decoder, "four_tap", capture_conv),
            patch.object(layer, "delta_decode", capture_delta),
        ):
            return forward(layer, hidden_states)

    reports = []
    with (
        patch.object(AscendBeamExecution, "_decode", observe_paths),
        patch.object(decoder.AscendGDN, "forward", observe_layer),
        GRLLM(model=model, kv_cache_memory_bytes=2**30, **options) as llm,
    ):
        params = BeamSearchParams(
            beam_width=max(_WIDTHS), max_tokens=3, temperature=0.0, ignore_eos=True
        )
        for seed in (0, 1):
            paths.clear()
            rng = random.Random(seed)
            prompt = [rng.randrange(1000, 2000) for _ in range(PROMPT_TOKENS)]
            (before,) = llm.collective_rpc("get_gr_beam_graph_runtime_stats")
            (out,) = llm.beam_search(
                [{"prompt_token_ids": prompt}], params, output_mode="full", use_tqdm=False
            )
            (after,) = llm.collective_rpc("get_gr_beam_graph_runtime_stats")
            qwen.check_dispatch(before, after, graph=graph)
            if not graph:
                assert after["eager_gdn_stats"]["gdn_layers"] == 18
            assert len(out.sequences) == 8 and len(traces) == 18
            owners = _parents(paths)
            for index, trace in enumerate(traces.values()):
                try:
                    _check_layer(trace, owners)
                except AssertionError as error:
                    raise AssertionError(f"seed={seed}, GDN layer={index}: {error}") from error
            reports.append(
                dict(
                    seed=seed,
                    prefixes=paths[1],
                    owners=owners,
                    layers=len(traces),
                    step_replays=after.get("step_replays"),
                    matched_children=len(owners) * len(traces),
                )
            )
    return dict(tokens=PROMPT_TOKENS, widths=_WIDTHS, top_k=_TOP_K, atol=0, rtol=0, checks=reports)


@pytest.mark.parametrize("mode", ["eager", "graph"])  # type: ignore[misc]
def test_qwen35_expanded_children(tmp_path: Path, mode: str) -> None:
    qwen.require_model(video=False)
    qwen.run_isolated(__file__, str(tmp_path), mode)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run expansion checks without -O")
    _run(Path(sys.argv[1]).resolve(), graph=len(sys.argv) < 3 or sys.argv[2] == "graph")
