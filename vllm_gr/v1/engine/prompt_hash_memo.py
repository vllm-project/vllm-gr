# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Bounded, EngineCore-local reuse and fast first-visit hashing for plain Beam prompts."""

from __future__ import annotations

import hashlib
import struct
import sys
from collections import OrderedDict
from typing import Any

import numpy as np
import numpy.typing as npt

_MAX_ENTRIES = 1024
_MAX_BYTES = 16 * 1024 * 1024
_SHA256_BYTES = 32
_MIN_VECTORIZED_BLOCK_SIZE = 4
_MAX_VECTORIZED_BLOCK_SIZE = 64
_MIN_VECTORIZED_BLOCKS = 32
_MAX_FAST_BLOCK_SIZE = 4096
_Domain = tuple[int, bytes]  # Native hash block size and first-block parent hash.
_HashChain = tuple[bytes, ...]

_MID = b"\x94("
_SUFFIX = b"t\x94N\x87\x94."
# 0 -> BININT ('J', 5B), 1 -> BININT2 ('M', 3B), 2 -> BININT1 ('K', 2B)
_OP_LUT = np.array([0x4A, 0x4D, 0x4B], dtype=np.uint8)
_LEN_LUT = np.array([5, 3, 2], dtype=np.uint8)
_MASK_LUT = np.array(
    [
        [True, True, True, True, True],
        [True, True, True, False, False],
        [True, True, False, False, False],
    ],
    dtype=np.bool_,
)
_PREFIX_CACHE: dict[int, bytes] = {}
_PREPARED_BLOCK_SIZES: set[int] = set()
_UNPACK_CACHE: dict[int, struct.Struct] = {}


def _ensure_prefix_cache(block_size: int) -> None:
    if block_size in _PREPARED_BLOCK_SIZES:
        return
    pack_u64 = struct.Struct("<Q").pack
    for tok_bytes_len in range(2 * block_size, 5 * block_size + 1):
        if tok_bytes_len not in _PREFIX_CACHE:
            # Frame body: SHORT_BINBYTES(2 + 32) + MEMOIZE(1) + MARK(1)
            # + tok_bytes_len + TUPLE(1) + MEMOIZE(1) + NONE(1) + TUPLE3(1) + MEMOIZE(1) + STOP(1)
            _PREFIX_CACHE[tok_bytes_len] = b"\x80\x05\x95" + pack_u64(42 + tok_bytes_len) + b"C\x20"
    _PREPARED_BLOCK_SIZES.add(block_size)


def _use_vectorized_block_size(block_size: int) -> bool:
    return (
        sys.byteorder == "little"
        and _MIN_VECTORIZED_BLOCK_SIZE <= block_size <= _MAX_VECTORIZED_BLOCK_SIZE
    )


class _ProbeRequest:
    """Minimal duck-typed Request used once per domain to verify native hash parity."""

    __slots__ = (
        "_all_token_ids",
        "all_token_ids",
        "block_hashes",
        "cache_salt",
        "kv_hints",
        "lora_request",
        "mm_features",
        "num_tokens",
        "prompt_embeds",
        "prompt_is_token_ids",
    )

    def __init__(self, tokens: npt.NDArray[np.int32]) -> None:
        token_list = tokens.tolist()
        self._all_token_ids = token_list
        self.all_token_ids = token_list
        self.block_hashes: list[bytes] = []
        self.num_tokens = len(token_list)
        self.mm_features: list[Any] = []
        self.lora_request = None
        self.cache_salt = None
        self.prompt_embeds = None
        self.prompt_is_token_ids = None
        self.kv_hints = None


def _hash_plain_blocks_unpack(
    tokens: npt.NDArray[np.int32],
    block_size: int,
    seed: bytes,
) -> list[bytes]:
    """Hash plain int32 blocks via ``struct.iter_unpack`` and vLLM's SHA-256.

    Unpacks each complete block directly into a tuple from the contiguous int32
    buffer without Python list slicing or per-block extra-key lookups. Faster
    than vectorized encoding for small block counts and large block sizes
    (such as Ascend V2's 128-token pages) where per-call NumPy dispatch and
    mixed-width boolean masking do not amortize.
    """
    num_blocks = len(tokens) // block_size
    if num_blocks <= 0:
        return []
    unpacker = _UNPACK_CACHE.get(block_size)
    if unpacker is None:
        unpacker = _UNPACK_CACHE[block_size] = struct.Struct(f"={block_size}i")

    from vllm.utils.hashing import sha256

    prev = seed
    out: list[bytes] = []
    append = out.append
    with memoryview(tokens[: num_blocks * block_size]) as view:
        for block in unpacker.iter_unpack(view):
            prev = sha256((prev, block, None))
            append(prev)
    return out


def _hash_plain_blocks_pickle_v5(
    tokens: npt.NDArray[np.int32],
    block_size: int,
    seed: bytes,
) -> list[bytes]:
    """Compute exact vLLM protocol-5 pickle + SHA-256 block hashes for plain int32 tokens.

    Produces byte-for-byte identical digests to
    ``vllm.utils.hashing.sha256((prev_hash, tuple(block_tokens), None))``
    for ``4 <= block_size <= 4096`` on little-endian hosts without per-block
    Python boxing or serializer calls.
    """
    num_blocks = len(tokens) // block_size
    if num_blocks <= 0:
        return []
    _ensure_prefix_cache(block_size)

    full = tokens[: num_blocks * block_size]
    num_tokens = full.size
    unsigned = full.view(np.uint32)
    u_min = int(unsigned.min())
    u_max = int(unsigned.max())

    sha = hashlib.sha256
    pref = _PREFIX_CACHE
    mid = _MID
    suf = _SUFFIX
    join = b"".join
    prev = seed
    out: list[bytes] = []
    append = out.append

    if u_min >= 65536:
        # All tokens require 5-byte BININT ('J'), including any negative int32 values.
        buf = np.empty((num_tokens, 5), dtype=np.uint8)
        buf[:, 0] = 0x4A
        buf[:, 1:5] = full.view(np.uint8).reshape(num_tokens, 4)
        stream = buf.tobytes()
        blen = block_size * 5
        prefix = pref[blen]
        for pos in range(0, len(stream), blen):
            prev = sha(join((prefix, prev, mid, stream[pos : pos + blen], suf))).digest()
            append(prev)
        return out

    if u_max < 256:
        # All tokens fit in 2-byte BININT1 ('K').
        buf = np.empty((num_tokens, 2), dtype=np.uint8)
        buf[:, 0] = 0x4B
        buf[:, 1] = full.astype(np.uint8)
        stream = buf.tobytes()
        blen = block_size * 2
        prefix = pref[blen]
        for pos in range(0, len(stream), blen):
            prev = sha(join((prefix, prev, mid, stream[pos : pos + blen], suf))).digest()
            append(prev)
        return out

    if u_min >= 256 and u_max < 65536:
        # All tokens fit in 3-byte BININT2 ('M').
        buf = np.empty((num_tokens, 3), dtype=np.uint8)
        buf[:, 0] = 0x4D
        buf[:, 1:3] = full.view(np.uint8).reshape(num_tokens, 4)[:, :2]
        stream = buf.tobytes()
        blen = block_size * 3
        prefix = pref[blen]
        for pos in range(0, len(stream), blen):
            prev = sha(join((prefix, prev, mid, stream[pos : pos + blen], suf))).digest()
            append(prev)
        return out

    if u_max < 65536:
        # Mixed 2-byte ('K') and 3-byte ('M') tokens: compact (N, 3) buffer.
        is_u8 = unsigned < 256
        buf = np.empty((num_tokens, 3), dtype=np.uint8)
        buf[:, 0] = np.where(is_u8, 0x4B, 0x4D)
        buf[:, 1:3] = full.view(np.uint8).reshape(num_tokens, 4)[:, :2]
        mask = np.ones((num_tokens, 3), dtype=np.bool_)
        mask[:, 2] = ~is_u8
        stream = buf[mask].tobytes()
        blk_lens = (3 * block_size - is_u8.reshape(num_blocks, block_size).sum(axis=1)).tolist()
    else:
        # General mixed widths: 2-byte ('K'), 3-byte ('M'), and 5-byte ('J').
        cls = (unsigned < 65536).astype(np.uint8)
        cls += unsigned < 256
        buf = np.empty((num_tokens, 5), dtype=np.uint8)
        buf[:, 0] = _OP_LUT[cls]
        buf[:, 1:5] = full.view(np.uint8).reshape(num_tokens, 4)
        stream = buf[_MASK_LUT[cls]].tobytes()
        blk_lens = _LEN_LUT[cls].reshape(num_blocks, block_size).sum(axis=1).tolist()

    pos = 0
    for blen in blk_lens:
        end = pos + blen
        prev = sha(join((pref[blen], prev, mid, stream[pos:end], suf))).digest()
        append(prev)
        pos = end
    return out


def _hash_plain_blocks(
    tokens: npt.NDArray[np.int32],
    block_size: int,
    seed: bytes,
) -> list[bytes]:
    """Hash plain int32 blocks using the fastest verified pure-Python path."""
    num_blocks = len(tokens) // block_size
    if num_blocks >= _MIN_VECTORIZED_BLOCKS and _use_vectorized_block_size(block_size):
        return _hash_plain_blocks_pickle_v5(tokens, block_size, seed)
    return _hash_plain_blocks_unpack(tokens, block_size, seed)


def _build_parity_probes(block_size: int) -> tuple[npt.NDArray[np.int32], ...]:
    """Build compact probes covering every vectorized encoder branch and block chaining."""
    i32_max = np.iinfo(np.int32).max

    u8_only = np.full(block_size, 42, dtype=np.int32)
    u8_only[0], u8_only[1], u8_only[2], u8_only[3] = 0, 1, 127, 255

    u16_only = np.full(block_size, 1000, dtype=np.int32)
    u16_only[0], u16_only[1], u16_only[2], u16_only[3] = 256, 512, 4096, 65535

    u32_only = np.full(block_size, 70000, dtype=np.int32)
    u32_only[0], u32_only[1], u32_only[2], u32_only[3] = 65536, 176383, -1, i32_max

    u8_u16_mix = np.full(block_size, 1000, dtype=np.int32)
    u8_u16_mix[0], u8_u16_mix[1], u8_u16_mix[2], u8_u16_mix[3] = 0, 255, 256, 65535

    full_mix = np.full(2 * block_size, 1000, dtype=np.int32)
    full_mix[0], full_mix[1], full_mix[2], full_mix[3] = 0, 255, 256, 65535
    full_mix[block_size : block_size + 4] = [65536, 176383, -1, i32_max]

    return (u8_only, u16_only, u32_only, u8_u16_mix, full_mix)


def _build_unpack_probe(block_size: int) -> npt.NDArray[np.int32]:
    """Build a compact two-block probe covering chaining and int32 boundaries."""
    probe = np.full(2 * block_size, 1000, dtype=np.int32)
    boundary = (0, 255, 256, 65535, 65536, 176383, -1, np.iinfo(np.int32).max)
    for idx, val in enumerate(boundary[: 2 * block_size]):
        probe[idx] = val
    return probe


def _verify_fast_hasher(core: Any, block_size: int, seed: bytes) -> bool:
    """Confirm the live native block hasher matches every active fast path."""
    if not (1 <= block_size <= _MAX_FAST_BLOCK_SIZE):
        return False
    probe_errors = (
        AttributeError,
        ImportError,
        IndexError,
        KeyError,
        RuntimeError,
        TypeError,
        ValueError,
    )
    if _use_vectorized_block_size(block_size):
        probes = _build_parity_probes(block_size)
        for idx, probe_tokens in enumerate(probes):
            expected = _hash_plain_blocks_pickle_v5(probe_tokens, block_size, seed)
            try:
                actual = core.request_block_hasher(_ProbeRequest(probe_tokens))
            except probe_errors:
                return False
            if not isinstance(actual, list) or actual != expected:
                return False
            if idx == len(probes) - 1:
                try:
                    unpack_expected = _hash_plain_blocks_unpack(probe_tokens, block_size, seed)
                except probe_errors:
                    return False
                if unpack_expected != actual:
                    return False
        return True

    probe_tokens = _build_unpack_probe(block_size)
    try:
        expected = _hash_plain_blocks_unpack(probe_tokens, block_size, seed)
        actual = core.request_block_hasher(_ProbeRequest(probe_tokens))
    except probe_errors:
        return False
    return isinstance(actual, list) and actual == expected


def _entry_charge(key_bytes: int, num_blocks: int) -> int:
    """Estimate retained storage, including per-hash and entry overhead."""
    return key_bytes + num_blocks * (_SHA256_BYTES + 64) + 256


class _PromptHashMemo:
    """LRU memo owned by one EngineCore and used only on the core thread.

    Hash identities do not own or pin native KV blocks. A native KV-cache
    reset does not invalidate the hashes; the bounded memo lives with the core.
    """

    def __init__(
        self,
        domain: _Domain,
        *,
        max_entries: int = _MAX_ENTRIES,
        max_bytes: int = _MAX_BYTES,
    ) -> None:
        if max_entries <= 0 or max_bytes <= 0:
            raise ValueError("Prompt hash memo limits must be positive")
        self.domain = domain
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._entries: OrderedDict[bytes, _HashChain] = OrderedDict()
        self._retained_bytes = 0
        self._verified_hasher: Any = None
        self._fast_hash_supported = False

    def can_fast_hash(self, core: Any) -> bool:
        hasher = getattr(core, "request_block_hasher", None)
        if hasher is None:
            return False
        if hasher is not self._verified_hasher:
            block_size, seed = self.domain
            self._fast_hash_supported = _verify_fast_hasher(core, block_size, seed)
            self._verified_hasher = hasher
        return self._fast_hash_supported

    def get(self, key: bytes) -> _HashChain | None:
        hashes = self._entries.get(key)
        if hashes is not None:
            self._entries.move_to_end(key)
        return hashes

    def put(self, key: bytes, hashes: _HashChain) -> None:
        charge = _entry_charge(len(key), len(hashes))
        if charge > self.max_bytes or key in self._entries:
            return
        while self._entries and (
            len(self._entries) >= self.max_entries or self._retained_bytes + charge > self.max_bytes
        ):
            old_key, old_hashes = self._entries.popitem(last=False)
            self._retained_bytes -= _entry_charge(len(old_key), len(old_hashes))
        self._entries[key] = hashes
        self._retained_bytes += charge


def _native_domain(core: Any) -> _Domain | None:
    cache = getattr(getattr(core, "vllm_config", None), "cache_config", None)
    prefix = getattr(core, "prefix_hash_config", None)
    if (
        not getattr(cache, "enable_prefix_caching", False)
        or getattr(prefix, "hash_algo", None) != "sha256"
        or getattr(prefix, "num_lookahead_tokens", None) != 0
        or not callable(getattr(core, "request_block_hasher", None))
    ):
        return None
    block_size = getattr(prefix, "hash_block_size", None)
    seed = getattr(prefix, "none_hash", None)
    if (
        type(block_size) is not int
        or block_size <= 0
        or type(seed) is not bytes
        or len(seed) != _SHA256_BYTES
    ):
        return None

    from vllm.v1.core import kv_cache_utils

    # Native hashing reads this process-global value for the first block.
    # Do not reuse a chain if the core's published hash domain disagrees.
    if seed != getattr(kv_cache_utils, "NONE_HASH", None):
        return None
    return block_size, seed


def _plain_prompt(request: Any) -> npt.NDArray[np.int32] | None:
    if (
        getattr(request, "block_hashes", None) is not None
        or getattr(request, "resumable", False)
        or getattr(request, "mm_features", None)
        or getattr(request, "lora_request", None) is not None
        or getattr(request, "cache_salt", None) is not None
        or getattr(request, "prompt_embeds", None) is not None
        or getattr(request, "prompt_is_token_ids", None) is not None
        or getattr(request, "kv_hints", None) is not None
    ):
        return None
    tokens = request.prompt_token_ids
    if (
        isinstance(tokens, np.ndarray)
        and tokens.dtype == np.int32
        and tokens.ndim == 1
        and tokens.flags.c_contiguous
    ):
        return tokens
    return None


def preprocess_gr_prompt(core: Any, request: Any) -> tuple[Any, int]:
    """Preprocess an owned GR request with fast first-visit hashing and LRU reuse.

    On a memo miss, computes the exact native SHA-256 chain after a one-time
    parity probe against ``core.request_block_hasher`` for the active domain:
    vectorized protocol-5 encoding for high-block-count prompts with
    ``4 <= block_size <= 64``, and direct ``struct.iter_unpack`` hashing for
    shorter prompts and larger block sizes. If the probe fails or the request
    is not a plain prompt, delegates directly to native preprocessing. Never
    memoizes externally supplied hashes.
    """
    tokens = _plain_prompt(request)
    domain = _native_domain(core) if tokens is not None else None
    if tokens is None or domain is None:
        return core.preprocess_add_request(request)

    block_size, seed = domain
    num_blocks = len(tokens) // block_size
    if not num_blocks:
        return core.preprocess_add_request(request)
    full_tokens = num_blocks * block_size
    charge = _entry_charge(full_tokens * tokens.itemsize, num_blocks)
    memo = getattr(core, "_gr_prompt_hash_memo", None)
    if memo is None or memo.domain != domain:
        memo = core._gr_prompt_hash_memo = _PromptHashMemo(domain)

    cacheable = charge <= memo.max_bytes
    key: bytes | None = None
    if cacheable:
        # Copy only the complete-block byte prefix into the immutable memo key:
        # no Python token list, per-block key, or retained mutable array view.
        with memoryview(tokens) as view:
            key = view[:full_tokens].tobytes()
        hashes = memo.get(key)
        if hashes is not None:
            # Native Request owns and appends to this list independently.
            request.block_hashes = list(hashes)
            return core.preprocess_add_request(request)

    if memo.can_fast_hash(core):
        request.block_hashes = _hash_plain_blocks(tokens, block_size, seed)

    preprocessed = core.preprocess_add_request(request)
    if cacheable and key is not None:
        native_request = preprocessed[0]
        native_hashes = getattr(native_request, "block_hashes", None)
        if (
            getattr(native_request, "num_prompt_tokens", None) == len(tokens)
            and isinstance(native_hashes, list)
            and len(native_hashes) == num_blocks
            and all(type(value) is bytes and len(value) == _SHA256_BYTES for value in native_hashes)
        ):
            memo.put(key, tuple(native_hashes))
    return preprocessed
