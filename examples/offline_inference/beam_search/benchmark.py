#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Benchmark offline Beam Search batches without starting a profiler."""

from __future__ import annotations

try:
    from . import _beam_common as common
except ImportError:
    if __package__:
        raise
    import _beam_common as common  # type: ignore[no-redef]


def main() -> None:
    args = common.prepare_args(mode="benchmark", description=__doc__)
    try:
        from . import _beam_runner
    except ImportError:
        if __package__:
            raise
        import _beam_runner  # type: ignore[no-redef]

    _beam_runner.run_entry(args)


if __name__ == "__main__":
    main()
