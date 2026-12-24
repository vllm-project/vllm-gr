# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Read user Store options and build the worker transfer stack."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from vllm.config.kv_transfer import KVTransferConfig

    from .worker import UserStoreTransfer, UserStoreWorker


@dataclass(frozen=True)
class UserStoreConfig:
    store_backend: Literal["local_host", "mooncake_store"]
    max_snapshot_bytes: int
    capacity_bytes: int | None
    config_path: str | None


def _positive_bytes(name: str, value: object) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"UserStoreConnector {name} must be a positive integer")
    return value


def read_user_store_config(transfer_config: KVTransferConfig | None) -> UserStoreConfig | None:
    if transfer_config is None or transfer_config.kv_connector != "UserStoreConnector":
        return None
    if transfer_config.kv_role != "kv_both":
        raise ValueError("UserStoreConnector requires kv_role='kv_both'")
    if getattr(transfer_config, "kv_load_failure_policy", "fail") != "recompute":
        raise ValueError("UserStoreConnector requires kv_load_failure_policy='recompute'")
    config = transfer_config.kv_connector_extra_config or {}
    backend = config.get("store_backend")
    if backend not in ("local_host", "mooncake_store"):
        raise ValueError("UserStoreConnector store_backend must be local_host or mooncake_store")
    allowed = {"store_backend", "max_snapshot_bytes"}
    allowed.add("capacity_bytes" if backend == "local_host" else "config_path")
    unknown = config.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown UserStoreConnector options: {sorted(unknown)}")
    limit = _positive_bytes("max_snapshot_bytes", config.get("max_snapshot_bytes", 256 << 20))
    if backend == "local_host":
        capacity = _positive_bytes("capacity_bytes", config.get("capacity_bytes", 1 << 30))
        return UserStoreConfig("local_host", min(limit, capacity), capacity, None)
    config_path = config.get("config_path")
    if config_path is not None and (not isinstance(config_path, str) or not config_path.strip()):
        raise ValueError("UserStoreConnector config_path must be a nonempty path")
    return UserStoreConfig("mooncake_store", limit, None, config_path)


def create_user_store_worker(
    config: UserStoreConfig, transfer: UserStoreTransfer
) -> UserStoreWorker:
    """Combine the selected store with the caller's device transfer."""

    from .worker import UserStoreWorker

    limit = _positive_bytes("max_snapshot_bytes", config.max_snapshot_bytes)
    store: LocalHostSnapshotStore | MooncakeSnapshotStore
    if config.store_backend == "local_host":
        from .backends.local_host import LocalHostSnapshotStore

        store = LocalHostSnapshotStore(_positive_bytes("capacity_bytes", config.capacity_bytes))
    elif config.store_backend == "mooncake_store":
        from .backends.mooncake_store import MooncakeSnapshotStore

        store = MooncakeSnapshotStore(config.config_path)
    else:
        raise ValueError(f"Unsupported UserStoreConnector backend: {config.store_backend!r}")
    try:
        return UserStoreWorker(store, transfer, max_snapshot_bytes=limit)
    except Exception:
        store.close()
        raise
