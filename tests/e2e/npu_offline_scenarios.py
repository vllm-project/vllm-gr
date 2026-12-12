# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Scenario matrix for the NPU offline raw e2e benchmark.

This is the single source of truth for the ``batch:beam:input`` scenario specs
that the daily NPU e2e benchmark executes. It is intentionally dependency-free
(no ``torch`` / ``vllm_gr`` import) so the dashboard's daily runner can load the
matrix on the host and the CPU test tier can cover the parsing without an
Ascend device.
"""

from __future__ import annotations

# batch 1/2/4 x (beam 128/256 x input 128/512/1024/5120/10240), mirroring the
# GPU matrix (input 2048 intentionally absent).
DEFAULT_SCENARIO_SPECS: tuple[str, ...] = (
    "1:128:128",
    "1:128:512",
    "1:128:1024",
    "1:128:5120",
    "1:128:10240",
    "1:256:128",
    "1:256:512",
    "1:256:1024",
    "1:256:5120",
    "1:256:10240",
    "2:128:128",
    "2:128:512",
    "2:128:1024",
    "2:128:5120",
    "2:128:10240",
    "2:256:128",
    "2:256:512",
    "2:256:1024",
    "2:256:5120",
    "2:256:10240",
    "4:128:128",
    "4:128:512",
    "4:128:1024",
    "4:128:5120",
    "4:128:10240",
    "4:256:128",
    "4:256:512",
    "4:256:1024",
    "4:256:5120",
    "4:256:10240",
)


def parse_scenario_spec(spec: str) -> dict[str, int]:
    """Parse one ``batch:beam:input`` spec (e.g. ``"1:128:128"``).

    Returns ``{"batch": ..., "beam": ..., "input": ...}`` and rejects any other
    shape so a misspelled matrix entry fails loudly instead of silently
    producing a wrong measurement.
    """
    parts = spec.strip().split(":")
    if len(parts) != 3 or not all(p.isascii() and p.isdigit() for p in parts):
        raise ValueError(
            f"invalid scenario spec {spec!r}: expected BATCH:BEAM:INPUT (e.g. 1:128:128)"
        )
    batch, beam, input_len = map(int, parts)
    if batch not in (1, 2, 4):
        raise ValueError(f"invalid scenario spec {spec!r}: batch must be 1, 2 or 4")
    if beam <= 0 or input_len < 2:
        raise ValueError(f"invalid scenario spec {spec!r}: beam must be positive and input >= 2")
    return {"batch": batch, "beam": beam, "input": input_len}


def scenario_slug(spec: str) -> str:
    """Render the dashboard scenario key for one spec (``b1-bw128-in128``)."""
    parsed = parse_scenario_spec(spec)
    return f"b{parsed['batch']}-bw{parsed['beam']}-in{parsed['input']}"
