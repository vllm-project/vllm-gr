# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from __future__ import annotations

from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from vllm_gr.config import CONSTRAINT_TABLE_FORMAT
from vllm_gr.constraints.table import (
    CONSTRAINT_TABLE_TENSOR_NAMES,
    ConstraintTable,
    ConstraintTableMetadata,
)

_TOKENIZER_DIGEST = "sha256:" + "b" * 64


def make_table(**overrides: object) -> ConstraintTable:
    tensors: dict[str, object] = {
        "first_token_ids": np.asarray([1, 3], dtype=np.int32),
        "prefix1_offsets": np.asarray([0, 0, 2, 2, 3, 3, 3], dtype=np.int32),
        "prefix1_values": np.asarray([2, 4, 5], dtype=np.int32),
        "prefix1_pair_keys": np.asarray([8, 10, 23], dtype=np.int64),
        "prefix2_value_offsets": np.asarray([0, 2, 3, 5], dtype=np.int32),
        "prefix2_values": np.asarray([0, 1, 3, 1, 4], dtype=np.int32),
    }
    tensors.update(overrides)
    total_bytes = sum(
        int(cast(NDArray[Any], tensors[name]).nbytes) for name in CONSTRAINT_TABLE_TENSOR_NAMES
    )
    metadata = tensors.pop(
        "metadata",
        ConstraintTableMetadata(
            format=CONSTRAINT_TABLE_FORMAT,
            artifact_digest=None,
            tokenizer_digest=_TOKENIZER_DIGEST,
            vocab_size=6,
            max_prefix1_degree=2,
            max_prefix2_degree=2,
            total_bytes=total_bytes,
        ),
    )
    return ConstraintTable(
        first_token_ids=cast(NDArray[np.int32], tensors["first_token_ids"]),
        prefix1_offsets=cast(NDArray[np.int32], tensors["prefix1_offsets"]),
        prefix1_values=cast(NDArray[np.int32], tensors["prefix1_values"]),
        prefix1_pair_keys=cast(NDArray[np.int64], tensors["prefix1_pair_keys"]),
        prefix2_value_offsets=cast(NDArray[np.int32], tensors["prefix2_value_offsets"]),
        prefix2_values=cast(NDArray[np.int32], tensors["prefix2_values"]),
        metadata=cast(ConstraintTableMetadata, metadata),
    )
