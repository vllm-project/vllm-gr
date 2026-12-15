# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import math

from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import BeamSearchParams as BaseBeamSearchParams

from vllm_gr.config import MAX_BEAM_WIDTH, MAX_CANDIDATE_WIDTH
from vllm_gr.config.beam_widths import (
    SUPPORTED_BEAM_WIDTH_SCHEDULE_STEPS,
    final_retained_width,
    per_parent_width_error,
)


class BeamSearchParams(
    BaseBeamSearchParams,  # type: ignore[misc]
    omit_defaults=True,  # type: ignore[call-arg]
    # required for @cached_property.
    dict=True,
):
    """Beam search parameters for text generation."""

    begin_token: str | None = None
    end_token: str | None = None
    # Controls behavior when a beam has no valid catalog token in the model's
    # top-K logprobs (all logprobs filtered to -inf).
    # "fill": fill logprob slots with valid catalog tokens at low score.
    # "null": leave all logprobs as -inf; the beam is excluded from selection.
    # None (the default) resolves per backend: Trie treats it as the
    # historical "fill"; the Constraint Table backend rejects an explicit
    # value because candidate validity is enforced in the Worker.
    catalog_strategy: str | None = None
    # CUDA/NPU V1. Each entry is the number of winners retained after that
    # generated token; beam_width remains the fixed storage capacity.
    dynamic_beam_widths: list[int] | None = None
    result_width: int | None = None
    # CUDA V1 only. Per-parent candidate count for each generated token.
    # When omitted, the historical K=W behavior is preserved.
    per_parent_beam_widths: list[int] | None = None

    def __post_init__(self) -> None:
        # GR pins vLLM 0.34.0, whose BeamSearchParams.__post_init__ only
        # validates beam_width; the finite length_penalty check landed in
        # newer upstream (vLLM #59506). Align with that newer upstream
        # validation here, while keeping this module's beam_width error
        # contract (the upstream _verify_num_sequences uses a different
        # bound). The batch validator (vllm_gr.v1.beam.batch_contracts)
        # already rejects non-finite penalties before dispatch on the normal
        # request path; this check surfaces the error earlier, at
        # BeamSearchParams construction time.
        if not math.isfinite(self.length_penalty):
            raise VLLMValidationError(
                f"length_penalty must be finite, got {self.length_penalty}.",
                parameter="length_penalty",
                value=self.length_penalty,
            )
        if (
            isinstance(self.beam_width, bool)
            or not isinstance(self.beam_width, int)
            or not 1 <= self.beam_width <= MAX_BEAM_WIDTH
        ):
            raise VLLMValidationError(
                f"beam_width must be an integer in [1, {MAX_BEAM_WIDTH}]",
                parameter="beam_width",
                value=self.beam_width,
            )
        if self.catalog_strategy is not None and self.catalog_strategy not in ("fill", "null"):
            raise VLLMValidationError(
                f"catalog_strategy must be 'fill', 'null', or None, got {self.catalog_strategy!r}",
                parameter="catalog_strategy",
                value=self.catalog_strategy,
            )
        decode_steps = (
            self.max_tokens - int(self.begin_token is not None) - int(self.end_token is not None)
            if type(self.max_tokens) is int
            else 0
        )
        widths = self.dynamic_beam_widths
        if widths is not None and (
            not isinstance(widths, list)
            or decode_steps not in SUPPORTED_BEAM_WIDTH_SCHEDULE_STEPS
            or len(widths) != decode_steps
            or any(type(width) is not int or not 1 <= width <= self.beam_width for width in widths)
        ):
            raise VLLMValidationError(
                "dynamic_beam_widths must contain one integer in [1, beam_width] "
                "per effective generation step (1, 2, or 3 steps)",
                parameter="dynamic_beam_widths",
                value=widths,
            )
        per_parent_beam_widths = self.per_parent_beam_widths
        if per_parent_beam_widths is not None:
            if (
                not isinstance(per_parent_beam_widths, list)
                or decode_steps not in SUPPORTED_BEAM_WIDTH_SCHEDULE_STEPS
                or len(per_parent_beam_widths) != decode_steps
                or any(
                    type(factor) is not int or not 1 <= factor <= MAX_CANDIDATE_WIDTH
                    for factor in per_parent_beam_widths
                )
            ):
                raise VLLMValidationError(
                    "per_parent_beam_widths must contain one integer in "
                    f"[1, {MAX_CANDIDATE_WIDTH}] per effective generation step",
                    parameter="per_parent_beam_widths",
                    value=per_parent_beam_widths,
                )
            error = per_parent_width_error(self.beam_width, widths, per_parent_beam_widths)
            if error is not None:
                raise VLLMValidationError(
                    error,
                    parameter="per_parent_beam_widths",
                    value=per_parent_beam_widths,
                )
        final_width = final_retained_width(self.beam_width, widths)
        if self.result_width is not None and (
            type(self.result_width) is not int or not 1 <= self.result_width <= final_width
        ):
            raise VLLMValidationError(
                f"result_width must be an integer in [1, {final_width}]",
                parameter="result_width",
                value=self.result_width,
            )
