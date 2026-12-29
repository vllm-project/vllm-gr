# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Validated public-output conversion for persistent Beam Search V1."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NoReturn, cast

from vllm.inputs import tokens_input

from vllm_gr.entrypoints.beam_search.boundary_tokens import boundary_token_id
from vllm_gr.entrypoints.beam_search.exceptions import BeamSearchEngineError
from vllm_gr.entrypoints.beam_search.protocol import (
    OfflineBeamSearchRequest,
    OnlineBeamSearchRequest,
)
from vllm_gr.entrypoints.common.detokenization import fast_batch_decode, fast_decode
from vllm_gr.models.tokenizer import get_bytelevel_decoder
from vllm_gr.outputs import CompactBeamSearchOutput, CompactBeamSearchSequence
from vllm_gr.v1.beam.batch_contracts import (
    BeamBatchFailure,
    BeamBatchOutput,
    BeamBatchRequest,
    BeamBatchResult,
    BeamOutputSequence,
    BeamRequestOutput,
    BeamSequenceColumns,
    sequence_columns,
)


def _raise_engine_error(code: str, message: str, item_index: int | None = None) -> NoReturn:
    raise BeamSearchEngineError(BeamBatchFailure(code, message, item_index))


def _result_output(result: BeamBatchResult) -> BeamBatchOutput:
    if result.failure is not None:
        raise BeamSearchEngineError(result.failure)
    return result.output  # type: ignore[return-value]


def _materialized_sequences(item: BeamRequestOutput) -> tuple[BeamOutputSequence, ...]:
    sequences = item.sequences
    if not isinstance(sequences, tuple):
        raise TypeError("public Beam output conversion requires materialized sequences")
    return sequences


def _compact_sequences(
    item: BeamRequestOutput, begin: tuple[int, ...], end: tuple[int, ...]
) -> tuple[CompactBeamSearchSequence, ...]:
    sequences = item.sequences
    if isinstance(sequences, BeamSequenceColumns):
        # Only complete, length-terminated paths use the columnar representation.
        tokens, scores, _ = sequence_columns(sequences)
        if scores is None:
            raise ValueError("compact Beam output requires cumulative logprobs")
        return tuple(
            CompactBeamSearchSequence(begin + tuple(row) + end, score, "length")
            for row, score in zip(tokens.tolist(), scores.tolist(), strict=True)
        )
    return tuple(
        CompactBeamSearchSequence(
            begin + sequence.token_ids + (end if sequence.finish_reason == "length" else ()),
            float(cast(float, sequence.cumulative_logprob)),
            sequence.finish_reason,
            sequence.stop_token_id,
        )
        for sequence in _materialized_sequences(item)
    )


def _token_id(tokenizer: Any, token: str | None, name: str) -> int | None:
    return boundary_token_id(tokenizer, token, name)


def _prompt_text(prompt: Any) -> str | None:
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, Mapping):
        text = prompt.get("prompt")
        if isinstance(text, str):
            return text
    return None


def _prompt_boundaries(
    tokenizer: Any,
    params: Any,
    boundary_token_ids: tuple[int | None, int | None] | None = None,
) -> tuple[int | None, int | None]:
    if boundary_token_ids is None:
        begin_token_id = _token_id(tokenizer, getattr(params, "begin_token", None), "begin_token")
        end_token_id = _token_id(tokenizer, getattr(params, "end_token", None), "end_token")
    else:
        begin_token_id, end_token_id = boundary_token_ids
    return begin_token_id, end_token_id


def _as_prompt_list(tokens: Any) -> list[int]:
    return tokens.tolist() if hasattr(tokens, "tolist") else list(tokens)


def _prepared_prompt_lists(request: BeamBatchRequest) -> list[list[int]]:
    """Materialize accepted prompts once per request, never per Beam."""
    return [_as_prompt_list(item.request.prompt_token_ids) for item in request.items]


def _original_prompt_lists(
    prepared_prompts: list[list[int]],
    begin_token_id: int | None,
) -> list[list[int]]:
    if begin_token_id is None:
        return prepared_prompts
    return [prepared[:-1] for prepared in prepared_prompts]


def _output_suffix(sequence: BeamOutputSequence, end_token_id: int | None) -> list[int]:
    suffix = list(sequence.token_ids)
    # end_token reserves one public-output position but is not sampled when a
    # fixed-length Beam survives. Stop completions already own their boundary
    # and must respect include_stop_token without an artificial end marker.
    if sequence.finish_reason == "length" and end_token_id is not None:
        suffix.append(end_token_id)
    return suffix


class _V1BeamTailMaterializer:
    """Populate one V1 Beam on first public access using PR380's lazy class."""

    __slots__ = ("_tokenizer", "_prepared", "_prompt_backend", "_prompt_text", "_sequence_type")

    def __init__(self, tokenizer: Any, prepared_prompt: list[int]) -> None:
        from vllm.entrypoints.generate.beam_search.utils import BeamSearchSequence

        self._sequence_type = BeamSearchSequence
        self._tokenizer = tokenizer
        # Materialized once per request; Beams only copy the reference list.
        self._prepared = prepared_prompt
        self._prompt_backend: object | None = None
        self._prompt_text: str | None = None

    def _decode(self, full: list[int], suffix: list[int]) -> str:
        # Decoder overrides and cleanup can change between two lazy reads.
        backend = get_bytelevel_decoder(self._tokenizer)
        if backend is None or not self._prepared:
            return fast_decode(self._tokenizer, full)

        if backend is not self._prompt_backend:
            prefix = backend.decode(self._prepared, skip_special_tokens=False)
            # ByteLevel concatenates bytes before lossy UTF-8 decoding. An
            # incomplete final character produces U+FFFD and may be completed
            # by the suffix. Decode the whole sequence in that case.
            self._prompt_text = None if prefix.endswith("\ufffd") else prefix
            self._prompt_backend = backend
        if self._prompt_text is None:
            return backend.decode(full, skip_special_tokens=False)
        return self._prompt_text + backend.decode(suffix, skip_special_tokens=False)

    def __call__(self, beam: Any, suffix: tuple[int, ...]) -> None:
        tail = list(suffix)
        full = self._prepared + tail
        text = self._decode(full, tail)
        # Promote before writing so the lazy setters cannot re-enter this call.
        beam.__class__ = self._sequence_type
        beam.tokens = full
        beam.text = text


class BeamSearchOutputProcessor:
    """Convert one trusted terminal result without retaining session state."""

    def __init__(
        self,
        tokenizer: Any,
        *,
        boundary_token_ids: tuple[int | None, int | None] | None = None,
        original_prompt_token_ids: tuple[tuple[int, ...], ...] | None = None,
    ) -> None:
        if tokenizer is None:
            raise ValueError("beam_search output conversion requires a tokenizer")
        self.tokenizer = tokenizer
        # Prepared IDs describe the accepted request, even if caller params
        # change while it runs. Direct output-converter callers still resolve.
        self._boundary_token_ids = boundary_token_ids
        self._original_prompt_token_ids = original_prompt_token_ids

    def _accepted_prompt(
        self,
        request: BeamBatchRequest,
        item_index: int,
        begin_token_id: int | None,
    ) -> tuple[int, ...]:
        """Accepted prompt IDs, reusing the caller-side snapshot when present."""
        if self._original_prompt_token_ids is not None:
            return self._original_prompt_token_ids[item_index]
        prepared = _as_prompt_list(request.items[item_index].request.prompt_token_ids)
        return tuple(prepared[:-1] if begin_token_id is not None else prepared)

    def process_outputs(
        self,
        call: OfflineBeamSearchRequest,
        request: BeamBatchRequest,
        result: BeamBatchResult,
    ) -> list[Any]:
        output = _result_output(result)
        try:
            begin_token_id, end_token_id = _prompt_boundaries(
                self.tokenizer, call.params, self._boundary_token_ids
            )

            if call.output_mode == "compact":
                begin = () if begin_token_id is None else (begin_token_id,)
                end = () if end_token_id is None else (end_token_id,)
                return [
                    CompactBeamSearchOutput(
                        sequences=_compact_sequences(item, begin, end),
                        prompt_token_ids=self._accepted_prompt(
                            request, item.item_index, begin_token_id
                        ),
                    )
                    for item in output.items
                ]

            from vllm.entrypoints.generate.beam_search.utils import (
                BeamSearchOutput,
                BeamSearchSequence,
            )

            from vllm_gr.entrypoints.beam_search.lazy_output import (
                _LazyMaterializedBeamSequence,
            )

            prepared_prompts = _prepared_prompt_lists(request)
            original_prompts = _original_prompt_lists(prepared_prompts, begin_token_id)
            end_suffix = () if end_token_id is None else (end_token_id,)
            converted = []
            for item in output.items:
                source_prompt = call.prompts[item.item_index]
                prompt = tokens_input(
                    original_prompts[item.item_index],
                    prompt=_prompt_text(source_prompt),
                    cache_salt=request.items[item.item_index].request.cache_salt,
                )
                materializer = _V1BeamTailMaterializer(
                    self.tokenizer, prepared_prompts[item.item_index]
                )
                lora_request = request.items[item.item_index].request.lora_request
                sequences = []
                for sequence in _materialized_sequences(item):
                    # Stop completions already carry their requested boundary.
                    suffix = sequence.token_ids
                    if sequence.finish_reason == "length":
                        suffix += end_suffix
                    # Finish native initialization before enabling lazy setters.
                    beam = BeamSearchSequence(
                        orig_prompt=prompt,
                        tokens=[],
                        logprobs=[],
                        lora_request=lora_request,
                        cum_logprob=float(cast(float, sequence.cumulative_logprob)),
                        text=cast(Any, (materializer, suffix)),
                        finish_reason=sequence.finish_reason,
                        stop_reason=sequence.stop_token_id,
                    )
                    if _LazyMaterializedBeamSequence is BeamSearchSequence:
                        materializer(beam, suffix)
                    else:
                        beam.__class__ = _LazyMaterializedBeamSequence
                    sequences.append(beam)
                converted.append(BeamSearchOutput(sequences=sequences))
            return converted
        except BeamSearchEngineError:
            raise
        except Exception as exc:
            _raise_engine_error("output_conversion_failed", str(exc))

    def process_online_outputs(
        self,
        call: OnlineBeamSearchRequest,
        request: BeamBatchRequest,
        result: BeamBatchResult,
    ) -> list[Any]:
        output = _result_output(result)
        try:
            begin_token_id, end_token_id = _prompt_boundaries(
                self.tokenizer, call.params, self._boundary_token_ids
            )
            original_prompts = _original_prompt_lists(
                _prepared_prompt_lists(request), begin_token_id
            )

            from vllm.outputs import CompletionOutput, RequestOutput

            results = []
            for item in output.items:
                item_index = item.item_index
                sequences = _materialized_sequences(item)
                completion_token_ids = [
                    ([] if begin_token_id is None else [begin_token_id])
                    + _output_suffix(sequence, end_token_id)
                    for sequence in sequences
                ]
                texts = fast_batch_decode(self.tokenizer, completion_token_ids)
                lora_request = request.items[item_index].request.lora_request
                completions = [
                    CompletionOutput(
                        index=choice_index,
                        text=text,
                        token_ids=token_ids,
                        cumulative_logprob=sequence.cumulative_logprob,
                        logprobs=None,
                        finish_reason=sequence.finish_reason,
                        stop_reason=sequence.stop_token_id,
                        lora_request=lora_request,
                    )
                    for choice_index, (sequence, token_ids, text) in enumerate(
                        zip(sequences, completion_token_ids, texts, strict=True)
                    )
                ]
                prompt_token_ids = original_prompts[item_index]
                prompt_text = _prompt_text(call.prompts[item_index])
                if prompt_text is None:
                    prompt_text = fast_decode(self.tokenizer, prompt_token_ids)
                results.append(
                    RequestOutput(
                        request_id=call.request_id,
                        prompt=prompt_text,
                        prompt_token_ids=prompt_token_ids,
                        prompt_logprobs=None,
                        outputs=completions,
                        finished=True,
                        lora_request=lora_request,
                    )
                )
            return results
        except BeamSearchEngineError:
            raise
        except Exception as exc:
            _raise_engine_error("output_conversion_failed", str(exc))
