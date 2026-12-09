# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import numpy as np
import pytest
from vllm.utils.hashing import sha256
from vllm.v1.core import kv_cache_utils as kv
from vllm.v1.engine import PrefixHashConfig
from vllm.v1.request import Request

from tests.v1.beam.test_numpy_tokens import native

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.mark.parametrize("block_size", [16, 64])  # type: ignore[misc]
@pytest.mark.parametrize("lookahead", [0, 1, 2])  # type: ignore[misc]
def test_native_prefix_hashes_match_frontend_and_incremental_paths(
    block_size: int, lookahead: int
) -> None:
    if getattr(kv, "NONE_HASH", None) is None:
        kv.init_none_hash(sha256)
    hasher = kv.get_request_block_hasher(block_size, sha256, lookahead)
    config = PrefixHashConfig("sha256", block_size, kv.NONE_HASH, lookahead)
    tokens = np.arange(2 * block_size + lookahead, dtype=np.int32)
    prompt = native(tokens[:-1])
    prompt.cache_salt = "salt"
    cold = Request.from_engine_core_request(prompt, hasher)
    assert len(cold.block_hashes) == 1

    prompt.block_hashes = [bytes(value) for value in cold.block_hashes]
    hashes = kv.frontend_block_hashes(prompt, config)
    assert hashes is not None
    warm = Request.from_engine_core_request(prompt, hasher, hashes.copy())
    assert warm.block_hashes == cold.block_hashes

    prompt.block_hashes = []
    assert kv.frontend_block_hashes(prompt, config) is None
    cold.append_output_token_ids(int(tokens[-1]))
    warm.append_output_token_ids(int(tokens[-1]))
    complete = native(tokens)
    complete.cache_salt = "salt"
    expected = Request.from_engine_core_request(complete, hasher)
    assert len(expected.block_hashes) == 2
    assert cold.block_hashes == warm.block_hashes == expected.block_hashes
