# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""The part of ``GRLLM`` that ``run.py`` uses, sent to a ``vllm serve --gr --grpc``."""

from collections.abc import Sequence
from itertools import pairwise
from types import SimpleNamespace
from typing import Any

import grpc

from vllm_gr.entrypoints.grpc.generated import vllm_engine_pb2 as pb
from vllm_gr.entrypoints.grpc.generated.vllm_engine_pb2_grpc import VllmEngineStub
from vllm_gr.sampling_params import BeamSearchParams


class GRPCEngine:
    def __init__(self, address: str) -> None:
        self.channel = grpc.insecure_channel(address)
        self.stub = VllmEngineStub(self.channel)

    def __enter__(self) -> "GRPCEngine":
        return self

    def __exit__(self, *exc: object) -> None:
        self.channel.close()

    def collective_rpc(self, method: str) -> list[dict]:
        raise NotImplementedError(f"the gRPC service has no {method}")

    def beam_search(
        self, prompts: Sequence[Any], params: BeamSearchParams, output_mode: str
    ) -> list[SimpleNamespace]:
        """One ``GenerateBatch`` for the batch. The request has no field for ``cache_salt``."""
        width = params.beam_width
        sampling = pb.SamplingParams(
            max_tokens=params.max_tokens,
            temperature=params.temperature,
            ignore_eos=params.ignore_eos,
        )
        # Unset, the server's length_penalty is 1.0.
        options = pb.BeamSearchOptions(beam_width=width, length_penalty=params.length_penalty)
        requests = [
            pb.GenerateRequest(
                tokenized=pb.TokenizedInput(input_ids=prompt["prompt_token_ids"]),
                sampling_params=sampling,
                beam_search=options,
            )
            for prompt in prompts
        ]
        response = self.stub.GenerateBatch(pb.BatchGenerateRequest(requests=requests), timeout=600)
        outputs = []
        for prompt, item in zip(prompts, response.items, strict=True):
            ids = list(item.beams.output_ids)
            scores = item.beams.cumulative_logprobs
            if len(scores) != width or list(item.beams.has_cumulative_logprob) != [True] * width:
                raise RuntimeError(f"{len(scores)} beams, expected {width}, each with a score")
            bounds = pairwise(item.beams.output_offsets)
            sequences = [
                SimpleNamespace(tokens=prompt["prompt_token_ids"] + ids[a:b], cum_logprob=score)
                for (a, b), score in zip(bounds, scores, strict=True)
            ]
            outputs.append(SimpleNamespace(sequences=sequences))
        return outputs
