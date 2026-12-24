# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import pytest
import torch

pytestmark = [pytest.mark.l2, pytest.mark.npu_test]


@pytest.mark.parametrize("separate", [True, False])  # type: ignore[misc]
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])  # type: ignore[misc]
def test_ascend_paged_kv_transfer(separate: bool, dtype: torch.dtype) -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        KVCacheConfig,
        KVCacheGroup,
        KVCacheTensor,
    )

    from vllm_gr.platforms.npu.kv_cache import PagedKVCache
    from vllm_gr.platforms.npu.user_store_transfer import AscendUserStoreTransfer

    names = ["layer.2", "layer.10"]
    spec = AttentionSpec(block_size=128, num_kv_heads=1, head_size=128, dtype=dtype)
    page = spec.page_size_bytes
    layers = dict.fromkeys(names, FullAttentionManager.layer_config(spec))
    config = KVCacheConfig(
        num_blocks=5,
        kv_cache_tensors=[KVCacheTensor(10 * page, names, 5 * page, page)],
        kv_cache_groups=[KVCacheGroup.from_layers(layers)],
    )
    cache = PagedKVCache(config, torch.device("npu"), extra_blocks=1)
    views = (
        {k: tuple(t.clone() for t in v.unbind()) for k, v in cache.caches.items()}
        if separate
        else cache.caches
    )
    transfer = AscendUserStoreTransfer(config)
    transfer.register_kv_caches(views)
    tensors = [t for name in sorted(names) for t in views[name]]
    assert len(transfer.device_regions()) == (4 if separate else 2)
    for i, t in enumerate(tensors):
        for b in range(6):
            t[b].fill_(10 * i + b)
    for invalid in ((0,), (5,), (1, 1), (-1,)):
        with pytest.raises(ValueError, match="page IDs"):
            transfer.page_addresses(invalid)
    src, dst = (3, 1), (2, 4)
    assert transfer.page_addresses(src) == [[t[b].data_ptr() for b in src] for t in tensors]
    before = [t.cpu() for t in tensors]
    transfer.copy_from_host(dst, transfer.copy_to_host(src))
    for t, expected in zip(tensors, before, strict=True):
        expected[list(dst)] = expected[list(src)]
        torch.testing.assert_close(t.cpu(), expected)
    tensor = tensors[0]
    with pytest.raises(ValueError, match="Overlapping"):
        AscendUserStoreTransfer(config).register_kv_caches(
            {**views, names[0]: (tensor[:-1], tensor[1:])}
        )
