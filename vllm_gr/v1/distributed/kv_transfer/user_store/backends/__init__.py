# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from ..protocol import is_valid_payload_sizes
from ..store import SnapshotStoreError


def _validate_read_sizes(sizes: tuple[int, ...]) -> None:
    if not is_valid_payload_sizes(sizes):
        raise SnapshotStoreError("A snapshot read requires positive integer payload sizes")
