# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from ..store import SnapshotStoreError


def _validate_read_sizes(sizes: tuple[int, ...]) -> None:
    if (
        not isinstance(sizes, tuple)
        or not sizes
        or any(type(size) is not int or size <= 0 for size in sizes)
    ):
        raise SnapshotStoreError("A snapshot read requires positive integer payload sizes")
