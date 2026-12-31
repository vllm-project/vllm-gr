# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Serializable snapshot identities and scheduler-to-worker plans."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

SnapshotLoadFailure = Literal["missing", "corrupt"]


@dataclass(frozen=True, slots=True)
class SnapshotVersionKey:
    """Identify a user's history version independently of its contents."""

    namespace: str
    cache_salt: str | None
    uid: str
    history_version: str

    def __post_init__(self) -> None:
        for name in ("uid", "history_version"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"UserStoreConnector {name} must be a nonempty string")
        if self.cache_salt is not None and not isinstance(self.cache_salt, str):
            raise ValueError("UserStoreConnector cache_salt must be a string or None")


@dataclass(frozen=True, slots=True)
class SnapshotKey:
    namespace: str
    cache_salt: str | None
    uid: str
    history_version: str
    history_length: int
    history_digest: str

    @property
    def version_key(self) -> SnapshotVersionKey:
        return SnapshotVersionKey(self.namespace, self.cache_salt, self.uid, self.history_version)


@dataclass(frozen=True, slots=True)
class SnapshotManifest:
    key: SnapshotKey
    generation: str
    num_tokens: int
    block_size: int
    layout_id: str
    sizes: tuple[int, ...]
    digests: tuple[str, ...] | None
    store_backend: Literal["local_host", "mooncake_store"] = "local_host"


@dataclass(frozen=True, slots=True)
class SnapshotLoadPlan:
    request_id: str
    operation_id: str
    manifest: SnapshotManifest
    block_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class SnapshotSavePlan:
    request_id: str
    operation_id: str
    key: SnapshotKey
    generation: str
    num_tokens: int
    block_size: int
    block_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class SnapshotReceipt:
    request_id: str
    operation_id: str
    generation: str
    kind: Literal["load", "save"]
    block_ids: tuple[int, ...]
    success: bool
    manifest: SnapshotManifest | None = None
    error: str | None = None
    load_failure: SnapshotLoadFailure | None = None


def _is_nonblank_string(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def is_valid_payload_sizes(sizes: object) -> bool:
    return (
        isinstance(sizes, tuple)
        and bool(sizes)
        and all(type(size) is int and size > 0 for size in sizes)
    )


def is_valid_manifest(manifest: object) -> bool:
    """Check the snapshot structure independently of the device layout."""
    if not isinstance(manifest, SnapshotManifest):
        return False
    key = manifest.key
    return (
        isinstance(key, SnapshotKey)
        and isinstance(key.namespace, str)
        and (key.cache_salt is None or isinstance(key.cache_salt, str))
        and _is_nonblank_string(key.uid)
        and _is_nonblank_string(key.history_version)
        and _is_sha256(key.history_digest)
        and type(key.history_length) is int
        and _is_nonblank_string(manifest.generation)
        and _is_nonblank_string(manifest.layout_id)
        and type(manifest.block_size) is int
        and manifest.block_size > 0
        and type(manifest.num_tokens) is int
        and 0 < manifest.num_tokens <= key.history_length
        and manifest.num_tokens % manifest.block_size == 0
        and is_valid_payload_sizes(manifest.sizes)
        and (
            (manifest.store_backend == "mooncake_store" and manifest.digests is None)
            or (
                manifest.store_backend == "local_host"
                and isinstance(manifest.digests, tuple)
                and len(manifest.digests) == len(manifest.sizes)
                and all(_is_sha256(digest) for digest in manifest.digests)
            )
        )
    )


def is_valid_receipt(receipt: SnapshotReceipt) -> bool:
    """Check the result fields after the scheduler matches the operation."""
    kind = receipt.kind
    if kind not in ("load", "save") or type(receipt.success) is not bool:
        return False
    manifest = receipt.manifest
    load_failure = receipt.load_failure
    manifest_is_none = manifest is None
    load_failure_is_none = load_failure is None
    if receipt.success:
        if receipt.error is not None or not load_failure_is_none:
            return False
        if kind == "load":
            return manifest_is_none
        return (
            manifest is not None
            and is_valid_manifest(manifest)
            and manifest.generation == receipt.generation
        )
    return (
        manifest_is_none
        and _is_nonblank_string(receipt.error)
        and (load_failure_is_none or (kind == "load" and load_failure in ("missing", "corrupt")))
    )
