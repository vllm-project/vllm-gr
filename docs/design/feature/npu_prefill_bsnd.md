# Ascend Prefill BSND graphs

The native Ascend ModelRunner owns the Prefill ACL Graph bank in
[`acl_graph.py`](../../../vllm_gr/platforms/npu/acl_graph.py). It supports
TND execution and optional fixed-shape BSND capture for full uncached prompts.

## Configuration

Enable `gr.prefill_graph_enabled` and specify `gr.npu_bsnd_capture_specs`
for desired token/batch pairs. The configured batch size is one of 1, 2 or 4,
and the total token bucket must be divisible by it. The BSND path requires
complete uncached prompts with each prompt fitting its per-request capacity.

## Replay and fallback

For BSND, each request occupies a fixed-width token row. Padding uses
graph-owned nonnegative scratch KV slots separate from live request pages;
only live token hidden states are compacted into the result. The TND path
uses actual query/KV lengths and updates graph tasks; padding uses graph-owned
scratch pages. A mismatched BSND shape can use the eligible TND or eager path.
A failed task update does not silently fall back to eager execution.

## Validation

See [`tests/ascend/test_acl_graph.py`](../../../tests/ascend/test_acl_graph.py)
for native graph coverage. Validate correctness independently from replay
and latency.
