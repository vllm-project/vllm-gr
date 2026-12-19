# Ascend Beam Decode execution

The native Ascend Worker runs Beam sessions with one output-producing
Prefill followed by Decode stages. The scheduler rejects ordinary sampling
requests before they reach the Worker.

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

The native attention backend uses paged fused infer attention for Prefill.
For each Beam Decode step, `cache_unshared_kv` appends new keys and values to
the suffix bank. `x_attention` reads the shared paged prompt and each beam's
suffix together. The operator binding checks the row count, KV geometry,
block table and Decode step before launching.

### KV reorder

After selection, the worker moves each surviving beam's suffix history from
its parent's rows into the new Beam order. The session's suffix KV is one
bank per batch size and input width. Its step capacity starts at the
request's Decode steps; when the graph manager has captured Decode graphs
and those steps fit the captured capacity, the bank is sized to the captured
step capacity instead. The standard path uses `PackedSuffixKV.reorder_to`,
which gathers the parent rows for all layers and both K and V in one
operation, so it does not depend on the Decode mode or on the order of the
parent indices.

With XAttention, `gr.npu_xllm_beam_decision` defaults to `true` and enables
xLLM selection and reorder on eligible steps.
A fixed-width middle XAttention step can use
`beam_search_group` at aligned widths up to 128. It passes request-local
parent indices and prefix sums to `select_unshared_kv` if the largest copy
fits its 95 KiB buffer per K/V plane. The capacity check uses the full
physical suffix axis in the active bank. In-place reorder keeps the graph's
suffix bank at the same address. The terminal step uses
`beam_search_rec_final_select` for aligned result and candidate widths and
skips KV reorder. Unsupported steps use the standard V2 decision and gather
path. Set `gr.npu_xllm_beam_decision: false` to use that path for all shapes.
xLLM's parent grouping and exact-tie selection may differ from the standard
V2 order.

Two winners with the same parent inherit the same suffix so far and can
append distinct tokens at the next step; both still read the request's paged
prompt KV. On the standard gather path, keeping the retained width writes to
a separate scratch bank before it replaces the active one, and changing the
width writes directly into a bank sized for the new width. The last stage
skips the reorder.

If the reorder raises, the worker marks the session as failed and propagates
the error. The session cannot resume and must be retired.

### Candidate selection

In the default full-vocabulary mode, each parent row is normalized in FP32 over
its complete finite model vocabulary before Top-K truncation. A temperature
of zero uses unscaled logits. Positive temperatures scale the logits before
normalization. A token's log probability stays the same when only the
requested candidate count changes.

On Ascend, a stable `torch.sort` keeps the exact local Top-K of each
vocabulary tile and merges the tiles by score and token ID into a
runner-owned workspace, while Triton kernels mask NaN and infinite logits,
accumulate the normalization sums and finalize the outputs. The PyTorch host
reference sorts the complete vocabulary instead. Large vocabularies and wide
Beam batches can make this selection step substantial.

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

The NPU stage projection owns three weight caches and refreshes them through
the weight-update lifecycle. Startup dummy calls use
the full LM head.

Each parent is normalized across the complete current SID family before Top-K.
This matches a full projection with other families masked before softmax;
it differs from normalization across the full vocabulary. Compare sliced and
full heads with the same stage domain when checking correctness.

### Caller-owned XAttention output

The attention layer supplies the destination tensor. The native backend
copies the result returned by `x_attention` into that tensor.

### Decode graph capture

The [native graph manager](../../../vllm_gr/platforms/npu/acl_graph.py)
captures a FULL graph for each eligible combination of request count and
input width. It uses the request counts in
[`gr.beam_batch_sizes`](../../configuration/README.md#batch-sizes-and-token-budgets)
that fit the scheduler. The widths include the maximum Beam width and
`gr.decode_graph_widths`. Each product must fit `max-num-batched-tokens`.
A graph owns a suffix KV bank for the configured Decode steps.

FULL replay requires the exact request count and width, the captured bank,
a prompt block table that fits, and a valid step. Equal row counts can still
need different banks. For example, B=1/W=32 and B=2/W=16 use separate graphs.
If a Beam step misses its graph, it can run eagerly.
[User-history KV](../../configuration/README.md#user-history-kv-residency)
supports B=1 and B=2 with fixed width on the native Ascend backend. At least
one size in `gr.beam_batch_sizes` must have both TND Prefill and FULL Decode
captures at startup. For each managed batch, Prefill matches the sum of
uncached query lengths exactly and checks every prompt against the KV bound.
Native row order may differ from caller order. Request IDs bind the hit
lengths, prompt pages and logits rows. Decode must reuse the captured
suffix bank for that batch and width. A missed required replay rejects the
batch and already issued stages drain without further model execution.

With `gr.beam_graph_enabled: false`, PIECEWISE Decode can use compiled
subgraphs at `gr.decode_graph_batch_size` and the maximum width. This requires
piecewise attention, an eligible direct logits projection, a matching
capture size, no LoRA adapters and no speculative decoding.

## Configuration

Native Ascend uses the xLLM XAttention operator for Beam Decode.
Setting `gr.npu_xllm_beam_decision: false` changes selection and KV reorder
while retaining XAttention. See [Ascend execution limits](../../configuration/README.md#ascend-npu-execution-limits).

## Performance

The graph manager measures the shared pool and private buffers during
[startup](ascend_kv_startup_plan.md#budget-and-capture). Check the captured
shapes, replay counts and Decode fallback count before comparing timings.

## Validation

Run the following checks in a [native Ascend environment](../../getting_started/installation/npu.md)
with an assigned device and a local OneRec checkpoint in `ONEREC_MODEL`.

```bash
export VLLM_PLUGINS=vllm_gr,vllm_gr_ascend
python -m pytest -c tests/ascend/pytest.ini tests/ascend/test_npu_xattention.py \
  tests/ascend/test_onerec_gr_beam.py
```

The [XAttention tests](../../../tests/ascend/test_npu_xattention.py)
compare Decode and suffix reorder against independent CPU results.
The [OneRec tests](../../../tests/ascend/test_onerec_gr_beam.py) check
Prefill, Decode, graph replay and table reload. Test the installed wheel
separately with `bash tools/ci/run_native_npu_tests.sh merge`.

## Source map

| Component | Responsibility |
| --- | --- |
| [xllm Decode](../../../vllm_gr/platforms/npu/ops/xattention.py) | Runs fused Decode through XAttention and checks the Beam geometry. |
| [Ascend Beam runner](../../../vllm_gr/platforms/npu/beam_runner.py) | Executes and samples each stage, selects candidates and reorders suffix KV. |
| [Suffix KV bank](../../../vllm_gr/platforms/npu/beam_state.py) | Holds Beam state and gathers parent suffix KV. |
| [Ascend graph manager](../../../vllm_gr/platforms/npu/acl_graph.py) | Captures and replays Prefill and Beam Decode graphs. |
