# Ascend Beam Decode execution

The independent Ascend backend is implemented in
[`vllm_gr/platforms/npu/`](../../../vllm_gr/platforms/npu/). The native
ModelRunner V2 uses Torch-NPU attention for Prefill and xLLM XAttention for
incremental Beam Decode. There is no Cascade Attention Decode fallback or
vendor ModelRunner.

## Execution ownership

The Worker owns the model runner and its device resources. The Beam runner
binds ordered logical requests to physical Decode rows; the Beam state owns
candidate history and the per-width suffix KV pools. Native KV cache and
attention metadata are managed by the runner, separately from GR candidate
selection and output processing.

### Candidate selection

The native runner supports full-vocabulary, SID-stage vocabulary and table
constraints. Selection preserves request-local parent identities, cumulative
scores, valid candidates and terminal histories. Catalog selection uses the
native constraint backend and required xLLM constrained Top-K operator.

### SID stage selection

Use `gr.sid_stage_vocab` for catalog-free SID-stage search and
`gr.npu_stage_lm_head` for eligible compact stage projections. Both use the
canonical GR configuration; stage projections can also be used with tables.

### KV reorder

XAttention consumes shared paged prefix KV and per-beam suffix KV. The native
runner reorders suffix KV according to selected request-local parents; the
graph and cache owner maintains valid storage lifetimes independently of
the selected candidate count.

### Decode graph capture

The native ACL Graph registry uses captured batch/width shapes and stable
buffer addresses. Replay copies live token, position, block-table and length
metadata into the captured buffers. A supported graph miss can execute eagerly
without changing its attention algorithm. Graph capture, replay counters and
successful end-to-end inference are distinct validation evidence.

### Caller-owned XAttention output

The legacy optional XAttention output binding is removed. The native runner
uses the supported xLLM operator binding built into the independent runtime.

## Configuration

- `gr.beam_graph_enabled` enables Beam Decode graph capture.
- `gr.decode_graph_widths` supplies configured Decode graph widths.
- `gr.prefill_graph_enabled` and `gr.npu_bsnd_capture_specs` control the
  [Prefill graph policy](npu_prefill_bsnd.md).

Optional Static Kernel and SuperKernel optimizations are enabled via
`additional_config.ascend_gr.enable_static_kernel` and
`additional_config.ascend_gr.enable_super_kernel`, respectively.

## Validation

Native functional and graph contracts live in
[`tests/ascend/`](../../../tests/ascend/). Kernel and complete model behavior
must be validated on an assigned Ascend device. Compare performance only
under matching workload, graph mode and runtime versions.

## Optional XAttention output binding

This optional legacy binding is no longer provided.
