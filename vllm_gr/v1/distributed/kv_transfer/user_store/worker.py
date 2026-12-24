# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Execute one page-aligned user-history transfer outside model replay."""

from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
from typing import TYPE_CHECKING, Protocol

from .backends.mooncake_store import MooncakeSnapshotStore
from .protocol import SnapshotManifest, SnapshotReceipt, is_valid_manifest
from .store import SnapshotPayloadError
from .store import UserStoreDrainError as UserStoreDrainError

if TYPE_CHECKING:
    from .protocol import SnapshotLoadPlan, SnapshotSavePlan
    from .store import SnapshotStore


class UserStoreTransfer(Protocol):
    """The platform owns the KV page layout and the device access fence."""

    @property
    def layout_id(self) -> str: ...

    def register_kv_caches(self, kv_caches: Mapping[str, object]) -> None: ...

    def payload_sizes(self, block_ids: tuple[int, ...], block_size: int) -> tuple[int, ...]: ...

    def device_regions(self) -> set[tuple[int, int]]: ...

    def page_addresses(self, block_ids: tuple[int, ...]) -> list[list[int]]: ...

    def drain(self) -> None: ...

    def copy_to_host(self, block_ids: tuple[int, ...]) -> tuple[bytes, ...]: ...

    def copy_from_host(self, block_ids: tuple[int, ...], payloads: tuple[bytes, ...]) -> None: ...


def _payload_digests(payloads: tuple[bytes, ...]) -> tuple[str, ...]:
    return tuple(sha256(payload).hexdigest() for payload in payloads)


class UserStoreWorker:
    """Use registered pages for Mooncake and bounded byte payloads for local storage."""

    def __init__(
        self,
        store: SnapshotStore | MooncakeSnapshotStore,
        transfer: UserStoreTransfer,
        *,
        max_snapshot_bytes: int = 256 << 20,
    ) -> None:
        if type(max_snapshot_bytes) is not int or max_snapshot_bytes <= 0:
            raise ValueError("max_snapshot_bytes must be a positive integer")
        self.store = store
        self.transfer = transfer
        self.max_snapshot_bytes = max_snapshot_bytes

    def register_kv_caches(self, kv_caches: Mapping[str, object]) -> None:
        self.transfer.register_kv_caches(kv_caches)
        if isinstance(self.store, MooncakeSnapshotStore):
            self.store.register_transfer(self.transfer)

    def _expected_sizes(
        self,
        block_ids: tuple[int, ...],
        block_size: int,
        num_tokens: int,
        history_length: int,
    ) -> tuple[int, ...]:
        if not 0 < num_tokens == len(block_ids) * block_size <= history_length:
            raise ValueError("Snapshot plan must cover whole pages within the verified history")
        sizes = self.transfer.payload_sizes(block_ids, block_size)
        if not sizes or any(size <= 0 for size in sizes):
            raise ValueError("A snapshot must cover at least one nonempty KV payload")
        if sum(sizes) > self.max_snapshot_bytes:
            raise ValueError("Snapshot exceeds max_snapshot_bytes")
        return sizes

    def restore_snapshot(self, plan: SnapshotLoadPlan) -> SnapshotReceipt:
        manifest = plan.manifest
        try:
            if not is_valid_manifest(manifest):
                raise ValueError("Snapshot manifest is malformed")
            sizes = self._expected_sizes(
                plan.block_ids,
                manifest.block_size,
                manifest.num_tokens,
                manifest.key.history_length,
            )
            direct = isinstance(self.store, MooncakeSnapshotStore)
            if (
                manifest.layout_id != self.transfer.layout_id
                or manifest.sizes != sizes
                or direct != (manifest.store_backend == "mooncake_store")
            ):
                raise ValueError("Incompatible snapshot backend or KV layout")
            if isinstance(self.store, MooncakeSnapshotStore):
                self.store.transfer_pages(manifest.generation, plan.block_ids, sizes, write=False)
            else:
                parts = self.store.batch_get(manifest.generation, sizes)
                if not isinstance(parts, tuple) or not all(isinstance(p, bytes) for p in parts):
                    raise ValueError("Invalid snapshot payloads")
                if tuple(map(len, parts)) != sizes or _payload_digests(parts) != manifest.digests:
                    raise SnapshotPayloadError("corrupt", "Local payload verification failed")
                self.transfer.copy_from_host(plan.block_ids, parts)
        except UserStoreDrainError:
            raise
        except Exception as error:
            return SnapshotReceipt(
                plan.request_id,
                plan.operation_id,
                manifest.generation,
                "load",
                plan.block_ids,
                False,
                error=str(error).strip() or type(error).__name__,
                load_failure=error.reason if isinstance(error, SnapshotPayloadError) else None,
            )
        return SnapshotReceipt(
            plan.request_id, plan.operation_id, manifest.generation, "load", plan.block_ids, True
        )

    def stage_snapshot(self, plan: SnapshotSavePlan) -> SnapshotReceipt:
        try:
            sizes = self._expected_sizes(
                plan.block_ids, plan.block_size, plan.num_tokens, plan.key.history_length
            )
            direct = isinstance(self.store, MooncakeSnapshotStore)
            parts = () if direct else self.transfer.copy_to_host(plan.block_ids)
            if not direct and tuple(map(len, parts)) != sizes:
                raise ValueError("Snapshot payload sizes do not match the transfer plan")
            manifest = SnapshotManifest(
                key=plan.key,
                generation=plan.generation,
                num_tokens=plan.num_tokens,
                block_size=plan.block_size,
                layout_id=self.transfer.layout_id,
                sizes=sizes,
                digests=None if direct else _payload_digests(parts),
                store_backend="mooncake_store" if direct else "local_host",
            )
            if not is_valid_manifest(manifest):
                raise ValueError("Snapshot manifest is malformed")
            if isinstance(self.store, MooncakeSnapshotStore):
                self.store.transfer_pages(plan.generation, plan.block_ids, sizes, write=True)
            else:
                self.store.batch_put(plan.generation, parts)
        except UserStoreDrainError:
            raise
        except Exception as error:
            return SnapshotReceipt(
                plan.request_id,
                plan.operation_id,
                plan.generation,
                "save",
                plan.block_ids,
                False,
                error=str(error).strip() or type(error).__name__,
            )
        return SnapshotReceipt(
            plan.request_id,
            plan.operation_id,
            plan.generation,
            "save",
            plan.block_ids,
            True,
            manifest=manifest,
        )

    def discard(self, generation: str) -> bool:
        return self.store.discard(generation)

    def close(self) -> None:
        self.store.close()
