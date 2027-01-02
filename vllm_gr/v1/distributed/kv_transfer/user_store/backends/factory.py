# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Select the storage backend without opening an unused SDK client."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..setup import UserStoreConfig
    from .local_host import LocalHostSnapshotStore
    from .mooncake_store import MooncakeSnapshotStore


class SnapshotStoreFactory:
    @staticmethod
    def create(config: UserStoreConfig) -> LocalHostSnapshotStore | MooncakeSnapshotStore:
        if config.store_backend == "local_host":
            from .local_host import LocalHostSnapshotStore

            capacity = config.capacity_bytes
            if type(capacity) is not int or capacity <= 0:
                raise ValueError("capacity_bytes must be a positive integer")
            return LocalHostSnapshotStore(capacity)
        if config.store_backend == "mooncake_store":
            if config.trust_mooncake_store is not True:
                raise ValueError("Mooncake requires trust_mooncake_store=true")
            from .mooncake_store import MooncakeSnapshotStore

            return MooncakeSnapshotStore(config.config_path)
        raise ValueError(f"Unsupported UserStoreConnector backend: {config.store_backend!r}")
