# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""GR prompt hash reuse preserves the native vLLM hashing contract."""

from collections import deque
from contextlib import nullcontext
from copy import copy
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import numpy as np
import pytest
from vllm.utils.hashing import sha256
from vllm.v1 import engine as native_engine
from vllm.v1.core import kv_cache_utils
from vllm.v1.engine.core import EngineCore

from tests.helpers.beam_requests import make_batch_request
from vllm_gr.v1.engine import prompt_hash_memo
from vllm_gr.v1.engine.core import GREngineCore
from vllm_gr.v1.engine.prompt_hash_memo import (
    _MAX_FAST_BLOCK_SIZE,
    _MAX_VECTORIZED_BLOCK_SIZE,
    _MIN_VECTORIZED_BLOCKS,
    _entry_charge,
    _hash_plain_blocks_pickle_v5,
    _hash_plain_blocks_unpack,
    _PromptHashMemo,
    preprocess_gr_prompt,
)

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]

_BLOCK = 4
_SEED = b"a" * 32
_VEC_PROBE_BLOCKS = 6  # 4 single-block uniform/compact probes + 1 two-block full-mix probe
_UNPACK_PROBE_BLOCKS = 2  # 1 two-block boundary probe for unpack-only domains


class _Core:
    """Preprocessing and hashing remain native."""

    _prepare_gr_batch = GREngineCore._prepare_gr_batch
    _admit_gr_batch = GREngineCore._admit_gr_batch
    scheduler = SimpleNamespace(gr_trie_count=1, gr_batch_admission=lambda *_: nullcontext())

    def __init__(self) -> None:
        if not hasattr(native_engine, "PrefixHashConfig"):
            pytest.skip("native frontend prompt hashing is unavailable")
        self.vllm_config = SimpleNamespace(
            cache_config=SimpleNamespace(enable_prefix_caching=True),
            lora_config=None,
            watermark_config=None,
            aux_output_config=SimpleNamespace(object_key_prefix=None),
        )
        self.prefix_hash_config = native_engine.PrefixHashConfig("sha256", _BLOCK, _SEED)
        self.mm_receiver_cache = None
        self.hashed_blocks = 0
        self.preprocessed = 0
        original_hasher = kv_cache_utils.get_request_block_hasher(_BLOCK, sha256)

        def hash_request(request: Any) -> list[Any]:
            hashes = cast(list[Any], original_hasher(request))
            self.hashed_blocks += len(hashes)
            return hashes

        self.request_block_hasher: Any = hash_request
        self.batch_queue: deque[Any] = deque(maxlen=2)
        self.batch_queue_size = 2
        self.added: list[Any] = []
        self._gr_prompt_hash_memo: _PromptHashMemo | None = None

    def preprocess_add_request(self, request: Any) -> tuple[Any, int]:
        self.preprocessed += 1
        return cast(tuple[Any, int], EngineCore.preprocess_add_request(cast(Any, self), request))

    def add_request(self, request: Any, wave: int) -> None:
        self.added.append((request, wave))


def _core(monkeypatch: pytest.MonkeyPatch) -> _Core:
    monkeypatch.setattr(kv_cache_utils, "NONE_HASH", _SEED, raising=False)
    return _Core()


def _owned(tokens: list[int]) -> Any:
    request = copy(make_batch_request(prompt_token_ids=tokens).items[0].request)
    request.prompt_token_ids = request.prompt_token_ids.astype(np.int32)
    return request


def _track_fast_hashes(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Count non-probe fast-hashed blocks by path without test-only production state."""
    counts = {"total": 0, "vectorized": 0, "unpack": 0}
    in_probe = [False]
    orig_verify = prompt_hash_memo._verify_fast_hasher
    orig_vec = prompt_hash_memo._hash_plain_blocks_pickle_v5
    orig_unpack = prompt_hash_memo._hash_plain_blocks_unpack

    def wrapped_verify(core: Any, block_size: int, seed: bytes) -> bool:
        in_probe[0] = True
        try:
            return cast(bool, orig_verify(core, block_size, seed))
        finally:
            in_probe[0] = False

    def wrapped_vec(tokens: Any, block_size: int, seed: bytes) -> list[bytes]:
        hashes = cast(list[bytes], orig_vec(tokens, block_size, seed))
        if not in_probe[0]:
            counts["vectorized"] += len(hashes)
            counts["total"] += len(hashes)
        return hashes

    def wrapped_unpack(tokens: Any, block_size: int, seed: bytes) -> list[bytes]:
        hashes = cast(list[bytes], orig_unpack(tokens, block_size, seed))
        if not in_probe[0]:
            counts["unpack"] += len(hashes)
            counts["total"] += len(hashes)
        return hashes

    monkeypatch.setattr(prompt_hash_memo, "_verify_fast_hasher", wrapped_verify)
    monkeypatch.setattr(prompt_hash_memo, "_hash_plain_blocks_pickle_v5", wrapped_vec)
    monkeypatch.setattr(prompt_hash_memo, "_hash_plain_blocks_unpack", wrapped_unpack)
    return counts


def test_memo_reuses_exact_native_hashes_without_sharing_mutable_lists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    core = _core(monkeypatch)
    fast = _track_fast_hashes(monkeypatch)
    tokens = [1, 2, 3, 4, 5, 6, 7, 8]
    reference, _ = core.preprocess_add_request(_owned(tokens))
    core.hashed_blocks = 0

    miss, _ = preprocess_gr_prompt(core, _owned(tokens))
    # Only the one-time parity probes hit native request_block_hasher.
    assert core.hashed_blocks == _VEC_PROBE_BLOCKS
    assert fast["total"] == 2
    assert fast["unpack"] == 2
    hit, _ = preprocess_gr_prompt(core, _owned(tokens))
    assert core.hashed_blocks == _VEC_PROBE_BLOCKS
    assert fast["total"] == 2
    assert hit.block_hashes == miss.block_hashes == reference.block_hashes
    assert hit.block_hashes is not miss.block_hashes

    hit.block_hashes.clear()
    again, _ = preprocess_gr_prompt(core, _owned(tokens))
    assert again.block_hashes == reference.block_hashes
    assert core.hashed_blocks == _VEC_PROBE_BLOCKS
    assert fast["total"] == 2


def test_partial_tail_and_incremental_native_hashing(monkeypatch: pytest.MonkeyPatch) -> None:
    core = _core(monkeypatch)
    fast = _track_fast_hashes(monkeypatch)
    first, _ = preprocess_gr_prompt(core, _owned([1, 2, 3, 4, 5]))
    hit_tokens = [1, 2, 3, 4, 6, 7, 8]
    hit, _ = preprocess_gr_prompt(core, _owned(hit_tokens))
    assert fast["total"] == 1
    assert hit.block_hashes == first.block_hashes

    reference, _ = core.preprocess_add_request(_owned(hit_tokens))
    hit.append_output_token_ids(9)
    reference.append_output_token_ids(9)
    assert len(hit.block_hashes) == 2
    assert hit.block_hashes == reference.block_hashes
    assert len(first.block_hashes) == 1

    different, _ = preprocess_gr_prompt(core, _owned([1, 2, 3, 5]))
    assert different.block_hashes[0] != first.block_hashes[0]


def test_memo_is_core_local_and_seed_scoped(monkeypatch: pytest.MonkeyPatch) -> None:
    core = _core(monkeypatch)
    other = _Core()
    fast = _track_fast_hashes(monkeypatch)
    tokens = [1, 2, 3, 4]
    first, _ = preprocess_gr_prompt(core, _owned(tokens))
    assert fast["total"] == 1
    second, _ = preprocess_gr_prompt(other, _owned(tokens))
    assert second.block_hashes == first.block_hashes
    assert fast["total"] == 2
    assert core._gr_prompt_hash_memo is not other._gr_prompt_hash_memo

    # A new native hash domain cannot replay the previous domain's chain.
    seed = b"b" * 32
    monkeypatch.setattr(kv_cache_utils, "NONE_HASH", seed)
    core.prefix_hash_config.none_hash = seed
    third, _ = preprocess_gr_prompt(core, _owned(tokens))
    assert fast["total"] == 3
    assert third.block_hashes != first.block_hashes

    # The process-global native seed can differ from a core's published seed.
    # In that case the optimization must defer to native hashing.
    native_before = other.hashed_blocks
    inconsistent, _ = preprocess_gr_prompt(other, _owned(tokens))
    assert other.hashed_blocks == native_before + 1
    assert inconsistent.block_hashes == third.block_hashes


def test_supplied_hashes_are_never_memoized(monkeypatch: pytest.MonkeyPatch) -> None:
    core = _core(monkeypatch)
    fast = _track_fast_hashes(monkeypatch)
    tokens = [1, 2, 3, 4]
    supplied = _owned(tokens)
    supplied.block_hashes = [b"s" * 32]
    external, _ = preprocess_gr_prompt(core, supplied)
    assert external.block_hashes == supplied.block_hashes
    assert core._gr_prompt_hash_memo is None
    native, _ = preprocess_gr_prompt(core, _owned(tokens))
    assert fast["total"] == 1
    assert native.block_hashes != external.block_hashes


@pytest.mark.parametrize(  # type: ignore[misc]
    "field,value",
    [
        ("cache_salt", "salt"),
        ("mm_features", [object()]),
        ("lora_request", object()),
        ("prompt_embeds", object()),
        ("prompt_is_token_ids", [True] * 4),
        ("resumable", True),
        ("kv_hints", object()),
    ],
)
def test_special_requests_delegate(monkeypatch: pytest.MonkeyPatch, field: str, value: Any) -> None:
    core = _core(monkeypatch)
    request = _owned([1, 2, 3, 4])
    setattr(request, field, value)
    original = Mock(return_value=(object(), 1))
    monkeypatch.setattr(core, "preprocess_add_request", original)
    assert preprocess_gr_prompt(core, request) == original.return_value
    original.assert_called_once_with(request)
    assert request.block_hashes is None
    assert core._gr_prompt_hash_memo is None


@pytest.mark.parametrize(  # type: ignore[misc]
    "unsupported", ["disabled", "lookahead", "hash_algorithm", "missing_config"]
)
def test_unsupported_native_hash_contract_delegates(
    monkeypatch: pytest.MonkeyPatch, unsupported: str
) -> None:
    core = _core(monkeypatch)
    if unsupported == "disabled":
        core.vllm_config.cache_config.enable_prefix_caching = False
    elif unsupported == "lookahead":
        core.prefix_hash_config.num_lookahead_tokens = 1
    elif unsupported == "hash_algorithm":
        core.prefix_hash_config.hash_algo = "sha256_cbor"
    else:
        del core.prefix_hash_config
    request = _owned([1, 2, 3, 4])
    original = Mock(return_value=(object(), 1))
    monkeypatch.setattr(core, "preprocess_add_request", original)
    assert preprocess_gr_prompt(core, request) == original.return_value
    original.assert_called_once_with(request)
    assert core._gr_prompt_hash_memo is None


@pytest.mark.parametrize("limit_by", ["entries", "bytes"])  # type: ignore[misc]
def test_memo_enforces_each_bound(monkeypatch: pytest.MonkeyPatch, limit_by: str) -> None:
    core = _core(monkeypatch)
    fast = _track_fast_hashes(monkeypatch)
    one_block_charge = _entry_charge(4 * _BLOCK, 1)
    core._gr_prompt_hash_memo = _PromptHashMemo(
        (_BLOCK, _SEED),
        max_entries=1 if limit_by == "entries" else 8,
        max_bytes=one_block_charge if limit_by == "bytes" else one_block_charge * 8,
    )
    preprocess_gr_prompt(core, _owned([1, 2, 3]))
    assert fast["total"] == 0
    preprocess_gr_prompt(core, _owned([1, 2, 3, 4]))
    preprocess_gr_prompt(core, _owned([5, 6, 7, 8]))
    preprocess_gr_prompt(core, _owned([1, 2, 3, 4]))
    assert fast["total"] == 3


def test_memo_evicts_least_recently_used_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    core = _core(monkeypatch)
    fast = _track_fast_hashes(monkeypatch)
    core._gr_prompt_hash_memo = _PromptHashMemo((_BLOCK, _SEED), max_entries=2)

    first = [1, 2, 3, 4]
    second = [5, 6, 7, 8]
    third = [9, 10, 11, 12]
    preprocess_gr_prompt(core, _owned(first))
    preprocess_gr_prompt(core, _owned(second))
    preprocess_gr_prompt(core, _owned(first))
    preprocess_gr_prompt(core, _owned(third))
    # The intervening hit protects the first prompt, despite its older insertion.
    preprocess_gr_prompt(core, _owned(first))
    assert fast["total"] == 3

    preprocess_gr_prompt(core, _owned(second))
    assert fast["total"] == 4


def test_oversized_prompt_does_not_evict_existing_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    core = _core(monkeypatch)
    fast = _track_fast_hashes(monkeypatch)
    core._gr_prompt_hash_memo = _PromptHashMemo(
        (_BLOCK, _SEED), max_bytes=_entry_charge(4 * _BLOCK, 1)
    )
    preprocess_gr_prompt(core, _owned([1, 2, 3, 4]))
    preprocess_gr_prompt(core, _owned([1, 2, 3, 4, 5, 6, 7, 8]))
    preprocess_gr_prompt(core, _owned([1, 2, 3, 4, 5, 6, 7, 8]))
    assert fast["total"] == 5
    # Oversized requests do not evict an existing eligible entry.
    preprocess_gr_prompt(core, _owned([1, 2, 3, 4]))
    assert fast["total"] == 5


def test_failed_preprocessing_does_not_publish_memo(monkeypatch: pytest.MonkeyPatch) -> None:
    core = _core(monkeypatch)
    fast = _track_fast_hashes(monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(core, "preprocess_add_request", Mock(side_effect=RuntimeError("failed")))
        with pytest.raises(RuntimeError, match="failed"):
            preprocess_gr_prompt(core, _owned([1, 2, 3, 4]))
    assert core._gr_prompt_hash_memo is not None
    assert len(core._gr_prompt_hash_memo._entries) == 0
    assert fast["total"] == 1
    preprocess_gr_prompt(core, _owned([1, 2, 3, 4]))
    assert len(core._gr_prompt_hash_memo._entries) == 1
    assert fast["total"] == 2
    preprocess_gr_prompt(core, _owned([1, 2, 3, 4]))
    assert fast["total"] == 2


def test_gr_admission_keeps_native_preprocessing_and_wire_request_ownership(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.config import execution
    from vllm_gr.v1.engine import beam_admission

    core = _core(monkeypatch)
    fast = _track_fast_hashes(monkeypatch)
    monkeypatch.setattr(execution, "require_beam_config", Mock())
    monkeypatch.setattr(execution, "validate_gr_execution_runtime", Mock())
    validate_device = Mock()
    monkeypatch.setattr("vllm_gr.v1.beam.admission.validate_gr_device_config", validate_device)
    monkeypatch.setattr(beam_admission, "validate_gr_request", Mock())
    batch = make_batch_request(prompt_token_ids=[1, 2, 3, 4])
    wire_request = batch.items[0].request
    assert wire_request.prompt_token_ids.dtype == np.int64

    GREngineCore.submit_gr_session(core, batch)
    GREngineCore.submit_gr_session(core, batch)
    assert validate_device.call_count == 2
    assert core.preprocessed == 2
    assert fast["total"] == 1
    assert len(core.added) == 2
    assert core.added[0][0].block_hashes == core.added[1][0].block_hashes
    assert wire_request.block_hashes is None
    assert wire_request.prompt_token_ids.dtype == np.int64


@pytest.mark.parametrize("block_size", [4, 8, 16, 32, 64, 128])  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "distribution",
    ["u8_only", "u16_only", "u32_only", "u8_u16_mix", "full_mix_with_boundaries"],
)
def test_fast_hash_matches_native_across_widths_and_block_sizes(
    monkeypatch: pytest.MonkeyPatch,
    block_size: int,
    distribution: str,
) -> None:
    monkeypatch.setattr(kv_cache_utils, "NONE_HASH", _SEED, raising=False)
    fast = _track_fast_hashes(monkeypatch)
    n_blocks = _MIN_VECTORIZED_BLOCKS
    n_tokens = block_size * n_blocks + 3  # Include a partial tail block.
    rng = np.random.default_rng(123 + block_size)
    if distribution == "u8_only":
        tokens = rng.integers(0, 256, size=n_tokens, dtype=np.int32)
    elif distribution == "u16_only":
        tokens = rng.integers(256, 65536, size=n_tokens, dtype=np.int32)
    elif distribution == "u32_only":
        tokens = rng.integers(65536, 176384, size=n_tokens, dtype=np.int32)
        tokens[0] = -1
        tokens[1] = np.iinfo(np.int32).min
        tokens[2] = np.iinfo(np.int32).max
    elif distribution == "u8_u16_mix":
        tokens = rng.integers(0, 65536, size=n_tokens, dtype=np.int32)
        tokens[0] = 0
        tokens[1] = 255
        tokens[2] = 256
        tokens[3] = 65535
    else:
        tokens = rng.integers(0, 176384, size=n_tokens, dtype=np.int32)
        boundary = [0, 1, 255, 256, 65535, 65536, 176383, -1, -256, np.iinfo(np.int32).min]
        tokens[: len(boundary)] = boundary

    core = _Core()
    core.prefix_hash_config = native_engine.PrefixHashConfig("sha256", block_size, _SEED)
    core.request_block_hasher = kv_cache_utils.get_request_block_hasher(block_size, sha256)

    native_req, _ = core.preprocess_add_request(_owned(tokens.tolist()))
    assert _hash_plain_blocks_pickle_v5(tokens, block_size, _SEED) == native_req.block_hashes
    assert _hash_plain_blocks_unpack(tokens, block_size, _SEED) == native_req.block_hashes

    fast["total"] = fast["vectorized"] = fast["unpack"] = 0
    gr_req, _ = preprocess_gr_prompt(core, _owned(tokens.tolist()))
    assert gr_req.block_hashes == native_req.block_hashes
    if block_size <= _MAX_VECTORIZED_BLOCK_SIZE:
        assert fast["vectorized"] == n_blocks
        assert fast["unpack"] == 0
    else:
        assert fast["unpack"] == n_blocks
        assert fast["vectorized"] == 0


def test_large_block_size_uses_two_block_probe_and_unpack_fast_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(kv_cache_utils, "NONE_HASH", _SEED, raising=False)
    fast = _track_fast_hashes(monkeypatch)
    core = _Core()
    block_size = 128
    core.prefix_hash_config = native_engine.PrefixHashConfig("sha256", block_size, _SEED)
    original_hasher = kv_cache_utils.get_request_block_hasher(block_size, sha256)

    def hash_request(request: Any) -> list[Any]:
        hashes = cast(list[Any], original_hasher(request))
        core.hashed_blocks += len(hashes)
        return hashes

    core.request_block_hasher = hash_request
    # 1,024 tokens at Ascend V2's 128-token block size = 8 complete blocks.
    tokens = list(range(1024))
    ref, _ = core.preprocess_add_request(_owned(tokens))
    core.hashed_blocks = 0

    first, _ = preprocess_gr_prompt(core, _owned(tokens))
    assert core.hashed_blocks == _UNPACK_PROBE_BLOCKS
    assert fast["unpack"] == 8
    assert fast["vectorized"] == 0
    assert first.block_hashes == ref.block_hashes

    second, _ = preprocess_gr_prompt(core, _owned(tokens))
    assert core.hashed_blocks == _UNPACK_PROBE_BLOCKS
    assert fast["total"] == 8
    assert second.block_hashes == ref.block_hashes


def test_fast_hash_falls_back_to_native_when_probe_disagrees(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    core = _core(monkeypatch)
    fast = _track_fast_hashes(monkeypatch)
    custom_hashed_blocks = 0

    def custom_hasher(request: Any) -> list[bytes]:
        nonlocal custom_hashed_blocks
        start = len(request.block_hashes)
        n_blocks = request.num_tokens // _BLOCK
        if start >= n_blocks:
            return []
        hashes = [bytes([i & 0xFF]) * 32 for i in range(start, n_blocks)]
        custom_hashed_blocks += len(hashes)
        return hashes

    core.request_block_hasher = custom_hasher
    first, _ = preprocess_gr_prompt(core, _owned([1, 2, 3, 4, 5, 6, 7, 8]))
    # First single-block probe fails (1 block) and native fallback hashes the request (2 blocks).
    assert custom_hashed_blocks == 3
    assert fast["total"] == 0
    assert first.block_hashes == [b"\x00" * 32, b"\x01" * 32]

    # Memo still caches the verified native hashes for subsequent identical prompts.
    second, _ = preprocess_gr_prompt(core, _owned([1, 2, 3, 4, 5, 6, 7, 8]))
    assert custom_hashed_blocks == 3
    assert second.block_hashes == first.block_hashes


def test_small_block_size_uses_unpack_and_oversized_block_size_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(kv_cache_utils, "NONE_HASH", _SEED, raising=False)
    fast = _track_fast_hashes(monkeypatch)

    # Small block_size (< 4) uses unpack fast path directly without falling back to native.
    core = _Core()
    core.prefix_hash_config = native_engine.PrefixHashConfig("sha256", 2, _SEED)
    original_hasher = kv_cache_utils.get_request_block_hasher(2, sha256)

    def hash_request(request: Any) -> list[Any]:
        hashes = cast(list[Any], original_hasher(request))
        core.hashed_blocks += len(hashes)
        return hashes

    core.request_block_hasher = hash_request
    req, _ = preprocess_gr_prompt(core, _owned([1, 2, 3, 4]))
    assert fast["unpack"] == 2
    assert fast["vectorized"] == 0
    assert core.hashed_blocks == _UNPACK_PROBE_BLOCKS
    ref, _ = core.preprocess_add_request(_owned([1, 2, 3, 4]))
    assert req.block_hashes == ref.block_hashes

    # Oversized block_size (> _MAX_FAST_BLOCK_SIZE) delegates to native hashing.
    monkeypatch.setattr(prompt_hash_memo, "_MAX_FAST_BLOCK_SIZE", 2)
    core_big = _core(monkeypatch)
    fast["total"] = fast["vectorized"] = fast["unpack"] = 0
    big_req, _ = preprocess_gr_prompt(core_big, _owned([1, 2, 3, 4]))
    assert fast["total"] == 0
    assert core_big.hashed_blocks == 1
    assert _MAX_FAST_BLOCK_SIZE == 4096
    big_ref, _ = core_big.preprocess_add_request(_owned([1, 2, 3, 4]))
    assert big_req.block_hashes == big_ref.block_hashes


def test_parity_probe_rejects_mismatch_in_uniform_width_and_unpack_branches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    core = _core(monkeypatch)
    original_vec = prompt_hash_memo._hash_plain_blocks_pickle_v5

    def corrupt_u8_only(tokens: Any, block_size: int, seed: bytes) -> list[bytes]:
        hashes = cast(list[bytes], original_vec(tokens, block_size, seed))
        if int(tokens.view(np.uint32).max()) < 256:
            return [b"\xff" * 32 for _ in hashes]
        return hashes

    monkeypatch.setattr(prompt_hash_memo, "_hash_plain_blocks_pickle_v5", corrupt_u8_only)
    assert _PromptHashMemo((_BLOCK, _SEED)).can_fast_hash(core) is False

    monkeypatch.setattr(prompt_hash_memo, "_hash_plain_blocks_pickle_v5", original_vec)
    original_unpack = prompt_hash_memo._hash_plain_blocks_unpack

    def corrupt_unpack(tokens: Any, block_size: int, seed: bytes) -> list[bytes]:
        hashes = cast(list[bytes], original_unpack(tokens, block_size, seed))
        return [b"\xee" * 32 for _ in hashes]

    monkeypatch.setattr(prompt_hash_memo, "_hash_plain_blocks_unpack", corrupt_unpack)
    assert _PromptHashMemo((_BLOCK, _SEED)).can_fast_hash(core) is False

    core_128 = _Core()
    core_128.prefix_hash_config = native_engine.PrefixHashConfig("sha256", 128, _SEED)
    core_128.request_block_hasher = kv_cache_utils.get_request_block_hasher(128, sha256)
    assert _PromptHashMemo((128, _SEED)).can_fast_hash(core_128) is False
