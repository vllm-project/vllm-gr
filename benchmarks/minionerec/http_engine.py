# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""The part of ``GRLLM`` that ``run.py`` uses, sent to a running ``vllm serve --gr``."""

from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import requests

from vllm_gr.sampling_params import BeamSearchParams


class HTTPEngine:
    def __init__(self, url: str, model: str) -> None:
        self.url = url.rstrip("/")
        self.model = model
        self.session = requests.Session()

    def __enter__(self) -> "HTTPEngine":
        return self

    def __exit__(self, *exc: object) -> None:
        self.session.close()

    def _post(self, path: str, body: dict[str, Any]) -> Any:
        response = self.session.post(f"{self.url}/{path}", json=body, timeout=600)
        if response.status_code != 200:
            raise RuntimeError(f"/{path}: HTTP {response.status_code}: {response.text[:500]}")
        return response.json()

    def collective_rpc(self, method: str) -> list[dict]:
        """vLLM serves this route only with ``VLLM_SERVER_DEV_MODE=1``."""
        return self._post("collective_rpc", {"method": method})["results"]

    def beam_search(
        self, prompts: Sequence[Any], params: BeamSearchParams, output_mode: str
    ) -> list[SimpleNamespace]:
        """One request for the batch. It has one ``cache_salt``, so the rows share the first's.

        The server returns beams best first and without scores, hence the NaN ``cum_logprob``.
        """
        width = params.beam_width
        body = {
            "model": self.model,
            "prompt": [prompt["prompt_token_ids"] for prompt in prompts],
            "cache_salt": prompts[0]["cache_salt"],
            "use_beam_search": True,
            "n": width,
            "max_tokens": params.max_tokens,
            "temperature": params.temperature,
            "ignore_eos": params.ignore_eos,
            "length_penalty": params.length_penalty,
            "include_stop_str_in_output": params.include_stop_str_in_output,
            "return_token_ids": True,
        }
        choices = self._post("v1/completions", body)["choices"]
        if len(choices) != width * len(prompts):
            raise RuntimeError(f"{len(choices)} beams for {len(prompts)} prompts of {width}")
        # Without scores, only a beam's place in the list tells its prompt and its rank.
        for i, choice in enumerate(choices):
            if choice["index"] != i:
                raise RuntimeError(f"choice {i} has index {choice['index']}")
        beams = [
            SimpleNamespace(tokens=c["prompt_token_ids"] + c["token_ids"], cum_logprob=float("nan"))
            for c in choices
        ]
        return [
            SimpleNamespace(sequences=beams[i : i + width]) for i in range(0, len(beams), width)
        ]
