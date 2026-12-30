# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from collections.abc import Sequence

SUPPORTED_BEAM_WIDTH_SCHEDULE_STEPS = (1, 2, 3)


def request_width_schedules(
    retained: tuple[int, ...] | None, expanded: tuple[int, ...] | None
) -> tuple[tuple[int, ...] | None, tuple[int, ...] | None]:
    """Only varying widths or a K below peak W need per-stage defaults."""
    dynamic = retained if retained and len(set(retained)) > 1 else None
    per_parent = (
        expanded
        if expanded and (len(set(expanded)) > 1 or retained and max(retained) > max(expanded))
        else None
    )
    return dynamic, per_parent


def stage_candidate_width(
    output_width: int, candidate_width: int | None, per_parent: Sequence[int] | None, stage: int
) -> int:
    """Only a per-parent schedule is clamped to the number of survivors."""
    if per_parent is not None:
        return min(per_parent[stage], output_width)
    return output_width if candidate_width is None else candidate_width


def matches_default_candidate_widths(
    beam_width: int,
    dynamic_beam_widths: tuple[int, ...] | None,
    candidate_width: int | None,
    per_parent: tuple[int, ...],
) -> bool:
    """Check whether omitting an explicit schedule would preserve the requested widths."""
    retained = dynamic_beam_widths or (beam_width,) * len(per_parent)
    # A scalar K stays fixed even when the request retains fewer beams.
    return per_parent == retained and (
        candidate_width is None or all(w == candidate_width for w in retained)
    )


def per_parent_width_error(
    beam_width: int,
    dynamic_beam_widths: Sequence[int] | None,
    per_parent_beam_widths: Sequence[int],
) -> str | None:
    """Check candidate capacity after the caller validates both schedules."""
    retained_widths = dynamic_beam_widths or (beam_width,) * len(per_parent_beam_widths)
    if per_parent_beam_widths[0] != retained_widths[0]:
        return "the first per-parent beam width must equal the first retained width"

    input_width = retained_widths[0]
    for candidate_width, output_width in zip(per_parent_beam_widths[1:], retained_widths[1:]):
        if output_width > input_width * candidate_width:
            return "each retained width must not exceed input_width * per_parent_beam_width"
        input_width = output_width
    return None


def final_retained_width(beam_width: int, dynamic_beam_widths: Sequence[int] | None) -> int:
    """Return the final retained width of a validated request."""
    return beam_width if dynamic_beam_widths is None else dynamic_beam_widths[-1]
