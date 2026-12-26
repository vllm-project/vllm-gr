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

For 128-wide heads, the native backend uses paged fused inference attention
for Prefill. On each Decode step, `cache_unshared_kv` appends new keys and
values to the suffix bank. `x_attention` reads the shared paged prompt and
each beam's suffix together. The binding checks the row count, KV geometry,
block table and Decode step before launching.

For 256-wide Qwen3.5 heads, CANN FIA handles both phases. Each Decode step
writes the new KV to the beam's suffix bank, gathers the shared prompt from
the page table and masks other beams' suffixes. The worker reorders KV and
GDN history using the same parent indices, including repeated parents.

For Qwen3.5-35B-A3B with one request, fixed Beam 128 and two graph Decode
steps, [incremental GDN](../../../vllm_gr/platforms/npu/qwen35/delta_decode.py)
keeps the shared prompt matrix `S0` read-only. Decode 1 stores the factors
of `S1 = exp(g) * S0 + u k^T` instead of a matrix per beam. Each pair of
value heads shares a key head. The update vector and log decay stay in
FP32. Decode 2 reconstructs only the selected parent's head on chip and
rounds it to BF16 before applying the next recurrence. Both steps compute
their current output before rounding the updated state. There is no third
Decode, so the final matrix never needs to be written back.

Separate graph pools keep the prompt and first-step factors alive across
replays. The startup plan distinguishes incremental and full-state layouts.
Convolution still needs a private window per child. Eager execution and
other geometries keep the CANN state gather and in-place update.

### KV reorder

After selection, the worker moves each surviving beam's suffix history from
its parent's rows into the new Beam order. The session's suffix KV is one
bank per batch size and input width. Its step capacity starts at the
request's Decode steps; when the graph manager has captured Decode graphs
and those steps fit the captured capacity, the bank is sized to the captured
step capacity instead. The standard path uses `PackedSuffixKV.reorder_to`,
which gathers the parent rows for all layers and both K and V in one
operation. If the width stays the same, it gathers into scratch space and
copies the result back to the original bank so its address stays stable.
If the width changes, it gathers directly into a bank sized for the new width.

On [eligible intermediate steps](../../configuration/README.md#xllm-fixed-width-beam-decision),
[`beam_search_group`](../../../vllm_gr/platforms/npu/ops/xllm_beam.py)
groups winners by parent. The runner subtracts each request's row offset
from both parent indices and cumulative child counts before passing them
to `select_unshared_kv` for in-place reorder. Two winners with the same
parent inherit the same history and can append distinct tokens on the next
step.

The final step skips KV reorder. It uses `beam_search_rec_final_select`
when eligible and the standard decision otherwise.

If the reorder raises, the worker marks the session as failed and propagates
the error. The session cannot resume and must be retired.

### Candidate selection

With a [constraint table](../module/constraint_tables.md#ascend), the runner
normalizes each parent's scores over the legal continuations of its prefix
in the selected Trie.
The session keeps the table version it acquired at Prefill across an
[online reload](weight_update.md#online-catalog-replacement).

In full-vocabulary mode, each parent row is normalized in FP32 over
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
family sizes and ID continuity are not hardcoded. This path constructs no
catalog artifact or fully connected triples and does not call constrained TopK.

With `gr.npu_stage_lm_head` enabled on a supported model, each stage projects
only its family. A family of 8192 tokens produces 8192 columns. The runner
refreshes the three weight caches on weight updates. When stage projection
is disabled or unsupported, the runner selects the family from full-head
logits. Startup dummy calls use the full LM head.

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
A missed graph can usually run eagerly. Qwen3.5 graph mode requires one
exact Prefill bucket and a fixed Beam width. It rejects mismatches and
does not switch to eager or PIECEWISE execution.
[User-history KV](../../configuration/README.md#user-history-kv-residency)
requires B=1, exact TND Prefill and FULL Decode. A missed required replay
rejects the stage.

With `gr.beam_graph_enabled: false`, PIECEWISE Decode can use compiled
subgraphs at `gr.decode_graph_batch_size` and the maximum width. This requires
piecewise attention, an eligible direct logits projection, a matching
capture size, no LoRA adapters and no speculative decoding.

## Configuration

Native Ascend selects the Decode implementation by head size. Worker
readiness and graph status report `xllm` for 128-wide heads and `fia` for
[Qwen3.5 MoE](../../user_guide/qwen35_ascend.md) with 256-wide heads.

The [Beam decision setting](../../configuration/README.md#xllm-fixed-width-beam-decision)
controls candidate selection independently of attention. Only XAttention
supports grouped in-place KV reorder. Qwen3.5 uses `PackedSuffixKV.reorder_to`
with the same parent indices as GDN state.
See [Ascend execution limits](../../configuration/README.md#ascend-npu-execution-limits).

## Performance

The graph manager measures the shared pool and private buffers during
[startup](ascend_kv_startup_plan.md#budget-and-capture). Check the captured
shapes, replay counts and Decode fallback count before comparing timings.

## Validation

Run the following checks in a [native Ascend environment](../../getting_started/installation/npu.md)
with an assigned device and a local OneRec checkpoint in `ONEREC_MODEL`.

```bash
export VLLM_GR_TARGET_DEVICE=npu
export VLLM_PLUGINS=vllm_gr,vllm_gr_ascend
python -m pytest -c tests/ascend/pytest.ini tests/ascend/test_npu_xattention.py \
  tests/ascend/test_xllm_beam.py tests/ascend/test_onerec_gr_beam.py
```

The [XAttention tests](../../../tests/ascend/test_npu_xattention.py)
compare Decode and suffix reorder against independent CPU results. The
[Beam decision tests](../../../tests/ascend/test_xllm_beam.py) cover width
limits, grouped reorder and final selection.
The [OneRec tests](../../../tests/ascend/test_onerec_gr_beam.py) check
Prefill, Decode, graph replay and table reload. Test the installed wheel
separately with `bash tools/ci/run_npu_wheel_tests.sh -v`.

## Source map

| Component | Responsibility |
| --- | --- |
| [XAttention](../../../vllm_gr/platforms/npu/ops/xattention.py) | Runs fused Decode and checks the Beam geometry. |
| [Qwen3.5 attention](../../../vllm_gr/platforms/npu/qwen35/attention.py) | Runs FIA with a shared prompt and masks each beam's private suffix. |
| [Ascend Beam runner](../../../vllm_gr/platforms/npu/beam_runner.py) | Executes and samples each stage, selects candidates and reorders suffix KV. |
| [Suffix KV bank](../../../vllm_gr/platforms/npu/beam_state.py) | Holds Beam state and gathers parent suffix KV. |
| [Ascend graph manager](../../../vllm_gr/platforms/npu/acl_graph.py) | Captures and replays Prefill and Beam Decode graphs. |
