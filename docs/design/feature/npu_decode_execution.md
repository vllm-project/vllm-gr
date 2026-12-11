# Ascend Beam Decode execution

Each Ascend ModelRunner V2 Decode step reads shared prompt KV and each
beam's suffix KV. The engine selects its Beam attention backend at startup.
After selection, the worker reorders the suffix histories for the surviving
parents.

![The engine selects xllm or cascade attention. After parent selection, the worker gathers suffix KV through scratch or into a different-width bank.](../../assets/npu_decode_dispatch.svg)

| Color or shape | Meaning |
| --- | --- |
| Green | Decode rows and session KV. |
| Yellow diamond | Independent dispatch check. |
| Cyan | xllm attention or a same-width KV gather. |
| Orange | Cascade attention or a different-width KV gather. |
| Pink | Candidate selection between the two decisions. |

## How it works

### Per-step dispatch

The [Ascend stage runner](async_scheduling.md#ascend-stage-execution) expands
each logical request into one row per input beam. The forward reads paged
prompt KV and session-owned suffix KV and writes the new KV. Once the worker
selects the winners, their parent indices identify the histories needed by the
next Decode.

When prefix-cache hits differ across requests, Ascend can pack the Prefill
rows in a different order from the Beam session. The V2 runner looks up
last-token indices by request ID and selects Prefill logits in session order.
Decode uses that same order for prompt block tables, prefix lengths, positions
and the winning tokens.

### Attention backend selection

The [V2 attention backend](../../../vllm_gr/v1/attention/backends/ascend_v2.py)
binds xllm or cascade when the engine starts. Ordinary work uses the native
Ascend attention path. For Beam Decode, both modes read the session's paged
prompt and its packed suffix KV.

| Engine mode | What it does |
| --- | --- |
| xllm | Appends the new suffix KV and computes prefix and suffix attention with XAttention. |
| Cascade | Appends the new suffix KV, runs separate prefix and suffix attention, and merges the results. |

Invalid Decode geometry or an unavailable configured backend raises an error.
Ascend CUSTOM attention rejects sliding windows, ALiBi, nonzero logits
softcap, attention sinks and FP8 KV caches.

### KV reorder

For a nonterminal Decode stage, the worker gathers the selected parents' KV
across all layers of its packed suffix bank. A same-width selection gathers
through a separate scratch buffer before copying back into the active bank.
A width change gathers into the destination bank for the new width. The
parent offsets keep each request's histories separate in both cases. Two
winners with the same parent can append different tokens at the next step.
The shared prompt KV stays in its native paged cache.

### Candidate selection

In the default full-vocabulary mode, each parent row is normalized in FP32 over
its complete finite model vocabulary before Top-K truncation. A temperature
of zero uses unscaled logits. Positive temperatures scale the logits before
normalization. A token's log probability stays the same when only the
requested candidate count changes.

On Ascend, the V2 runner uses the device candidate selector. The host
reference sorts the complete vocabulary in FP32. Large vocabularies and wide
Beam batches can make unconstrained selection substantial.

NaN and infinite logits are excluded. When fewer than K finite tokens are
available, remaining slots have `valid_mask=False` and a score of negative
infinity. A completely invalid row produces no valid candidates. Exact score ties
prefer the smaller token ID. These guards make the candidate contract explicit;
they do not imply bitwise parity across different model kernels or devices.

### SID stage selection

With [SID token families enabled](../../configuration/README.md#sid-token-families-without-a-catalog),
Prefill selects SA, the first Decode selects SB, and the second selects SC.
The engine validates the tokenizer's family IDs and retains all members;
family sizes and ID continuity are not hardcoded. A checkpoint with 8192
tokens per family projects to 8192 columns per stage. This path constructs no
catalog artifact or fully connected triples and does not call constrained TopK.

Where the direct Qwen logits path is eligible, the NPU stage projection
owns three weight caches and refreshes them during weight updates. Other
models retain their native `compute_logits()` behavior. Ordinary generation
and startup dummy calls use the full LM head.

Each parent is normalized across the complete current SID family before Top-K.
This matches a full projection with other families masked before softmax;
it differs from normalization across the full vocabulary. Compare sliced and
full heads with the same stage domain when checking correctness.

### Caller-owned XAttention output

The V2 xllm path passes the caller's output buffer to `x_attention`. It
must match the query shape, dtype and device, be contiguous, and have
storage separate from every input. With the compatible optional binding,
the kernel writes to this buffer directly.

| Binding and destination | Action |
| --- | --- |
| Compatible | Invoke XAttention with the caller's buffer. |
| Binding absent or incompatible | Use the allocating API and copy the result. |
| The native call fails after it starts | Propagate the error; the destination may already hold partial output. |

The loader verifies the build receipt, Python ABI, runtime versions and the
identities of the binding, operator library and ACLNN provider.

### Decode graph capture

The Ascend V2 graph manager captures FULL xllm Decode for the configured
logical batch size and eligible input beam widths at startup. Replay needs
an exact `(batch, width)` entry, that entry's captured suffix bank, a block
table within the captured column limit, and a Decode step within capacity.
Dynamic width schedules can use separate captured banks for their input
widths. Admission and eager workspace capacity are independent of the
captured shapes.

With GR FULL Decode disabled, the xllm path can replay vendor PIECEWISE
subgraphs if the compilation config, model and exact physical row count meet
the capture requirements. Other valid shape misses use eager execution.
User-history KV requests require a live xllm FULL Decode graph for batch
size 1 and reject the request if that replay is unavailable. See the
[V2 graph manager](../../../vllm_gr/v1/worker/npu/v2/acl_graph.py) for the
capture and binding checks.

## Configuration

| `gr.npu_decode_execution` | Backend selection at startup |
| --- | --- |
| `null` (default) | Use xllm if xllm-ops is available, otherwise cascade. |
| `xllm` | Require xllm-ops. Use XAttention for eligible incremental Beam batches. |
| `cascade` | Always use separate prefix and suffix attention with a merge. |

`gr.beam_graph_enabled` allows Beam Decode graph use. Device requirements and
serving settings are in [Ascend execution limits](../../configuration/README.md#ascend-npu-execution-limits).

## Performance

XAttention combines prefix and suffix attention in one operator. On compatible
batches, the optional output binding also removes a temporary allocation and a
copy. The [binding verification steps](#optional-xattention-output-binding)
show how to compare outputs on an Ascend device and check graph replay.

## Validation

The [V2 public API tests](../../../tests/e2e/test_onerec_public_api_npu.py) cover
OneRec eager and FULL Decode replay, repeated shape switches, and eager
execution at B=5 and B=8. The [dynamic Beam test](../../../tests/e2e/test_dynamic_beam_npu.py)
checks output parity and exercises ordinary generation in the same engine.

The historical 0.30 full-vocabulary validation used ModelRunner V1 and
Qwen3-0.6B-OneRecVocab BF16 at B=1/W=128 with eight KV heads and head
dimension 128. Those runs covered five and six generated tokens in eager
and FULL Decode Graph modes. Current generation limits are in
[Ascend admission](../../configuration/README.md#full-vocabulary-generation).

Run the focused regressions in the complete Ascend environment:

```bash
python -m pytest tests/v1/engine/test_unconstrained_beam_npu.py \
  tests/v1/engine/test_unconstrained_runner_config_npu.py \
  tests/ops/npu/test_npu_sid_stage_vocab.py \
  tests/engine/test_sid_stage_config_npu.py \
  tests/v1/worker/test_sid_stage_loading_npu.py \
  tests/ops/test_stage_logits_npu.py \
  tests/entrypoints/beam_search/test_beam_search_input_processor.py \
  tests/v1/worker/test_ascend_v2_execution_capacity.py \
  tests/kernels/test_unconstrained_topk_npu.py \
  tests/kernels/test_sid_stage_topk_npu.py
```

The [Ascend attention parity tests](../../../tests/kernels/test_beam_attn_xllm_parity_npu.py)
compare xllm with cascade; the [binding tests](../../../tests/ops/npu/test_npu_xattention_out_binding.py)
cover discovery of the optional `vllm_gr_xattention_out_ext` extension.

## Optional XAttention output binding

The [caller-owned output path](#caller-owned-xattention-output)
uses a separate extension around the installed kernel. The build needs the
xllm-ops helper header `test/python_test/pytorch_npu_helper.hpp` and checks
the runtime versions before compiling.

Run these commands inside the prepared NPU environment, from the vLLM-GR
repository root after completing [Ascend installation](../../getting_started/installation/npu.md).
Set `XLLM_OPS_DIR` to the source checkout used to build the
installed xllm-ops library. Keep the CANN and custom operator environment
loaded in the current shell.

```bash
export XLLM_OPS_DIR=/path/to/the/installed/xllm-ops/source
export XATTENTION_OUT_BUILD="$PWD/build/xattention-out"

# Inspect the build plan. This command does not compile or install anything.
python tools/npu/xattention_out/build.py \
  --xllm-ops-dir "$XLLM_OPS_DIR" \
  --output-dir "$XATTENTION_OUT_BUILD"

# Build the optional binding in a fresh directory.
python tools/npu/xattention_out/build.py \
  --execute \
  --xllm-ops-dir "$XLLM_OPS_DIR" \
  --output-dir "$XATTENTION_OUT_BUILD"

export PYTHONPATH="$XATTENTION_OUT_BUILD/lib:$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import torch_npu, custom_ops_lib, vllm_gr_xattention_out_ext as m; print(m.__file__)'
```

Keep the receipt next to the binary and the output directory on `PYTHONPATH`
for spawned workers. Restart the engine after changing the extension. To use
the allocating route, start the engine without that directory on `PYTHONPATH`.

Validate against the installed allocating kernel in the prepared environment:

```bash
VLLM_GR_TARGET_DEVICE=npu python -m pytest \
  tests/ops/npu/test_npu_xattention_out.py \
  tests/ops/npu/test_npu_xattention_out_binding.py -q
VLLM_GR_TARGET_DEVICE=npu VLLM_GR_TEST_XATTENTION_OUT_REQUIRED=1 \
  python -m pytest tests/kernels/test_x_attention_out_npu.py -q
```

The required-addon device test checks parity and graph replay and fails
when the extension is unavailable. Full-model validation depends on the
intended request geometry and catalog.

## Source map

| File | Responsibility |
| --- | --- |
| [xllm attention](../../../vllm_gr/v1/worker/npu/v2/ops/xattention.py) | Appends suffix KV and invokes fused Decode. |
| [Cascade attention](../../../vllm_gr/v1/worker/npu/v2/ops/cascade.py) | Computes separate prefix and suffix contributions. |
| [Ascend Beam runner](../../../vllm_gr/v1/worker/npu/v2/beam_runner.py) | Expands requests into beam rows and selects candidates. |
| [Packed Beam state](../../../vllm_gr/v1/worker/npu/v2/beam_state.py) | Gathers selected parents' suffix KV. |
