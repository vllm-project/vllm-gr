# Ascend Beam KV startup plans

With `VLLM_ENABLE_STARTUP_PLAN=1`, the native Ascend Worker can reuse a
previously measured KV budget. vLLM owns the on-disk format, device and
rank matching, and the free-memory check.

## Resolved plan

After model load, the [Worker](../../../vllm_gr/platforms/npu/backend/worker/worker.py)
adds the native backend identity, requested memory, runtime suffix
reservation, postprocessing workspace size and resolved graph plan to
vLLM's configuration fingerprint. This separates native plans from plans
produced by the previous provider.

The graph plan includes FULL and PIECEWISE Decode shapes, BSND shapes,
TND buckets, batch and KV limits, step capacity, table dimensions, private
page count and resolved options. TND capture starts with the largest bucket
to share compatible FIA workspaces. Replay searches in ascending bucket order.
BSND uses separate storage. Private Prefill pages cover the largest TND
bucket rounded up to 128-token pages plus the graph batch limit.
The scheduler sees only its own logical pages.

## Budget and capture

1. An explicit `kv_cache_memory_bytes` bypasses plan lookup and saving.
   A matching plan supplies the final KV budget if the current free memory
   meets the recorded baseline. Both paths still warm the model and operators.
2. On an automatic miss, the Worker profiles non-KV memory and reserves the
   runtime suffix buffers. It binds temporary KV and measures the change in
   free memory while capturing the same graphs used at startup. This covers
   the graph pool, Decode banks and Prefill workspaces. Private KV pages
   are counted separately because the probe allocates them before measurement.
3. The graph manager synchronizes before resetting the probe graphs and
   restoring the original layer bindings. If synchronization fails, it
   retains those resources until cleanup can be retried.
4. The Worker binds persistent KV and captures the serving graphs. Only a
   successful automatic startup can save a new plan. Weight reload refreshes
   derived projections and recaptures graphs when their bindings change.
