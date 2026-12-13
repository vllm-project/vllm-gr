# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Access the optional UserStore scheduler and drain completed save references."""

from typing import Any


def get_user_store_scheduler(scheduler: Any) -> Any:
    return getattr(getattr(scheduler, "connector", None), "user_store_scheduler", None)


def release_user_store_save_pins(scheduler: Any) -> None:
    store = get_user_store_scheduler(scheduler)
    if store is None:
        return
    pins = getattr(scheduler, "_gr_user_store_save_pins", {})
    for request_id, released_ids in store.take_released_saves():
        blocks = pins.get(request_id)
        if blocks is None or tuple(block.block_id for block in blocks) != released_ids:
            raise RuntimeError("UserStoreConnector released an unknown save lease")
        scheduler.kv_cache_manager.block_pool.free_blocks(reversed(blocks))
        pins.pop(request_id)
