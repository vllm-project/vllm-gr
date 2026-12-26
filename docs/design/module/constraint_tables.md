# Constraint table layout and execution

The [configuration guide](../../configuration/constraint_tables.md) covers
building an artifact and choosing a Trie per prompt. The compiler, artifact
loader and device backends share a three-stage table representation. Each stage
restricts the next SID token to legal continuations of the prefix.

## Artifact layout

A single-Trie safetensors file (`constraint_table_v1`) contains six tensors. A
multi-Trie file (`constraint_table_v2`) adds `first_token_offsets` and records
`trie_count` in its metadata. All Tries share a model vocabulary and tokenizer.
Let `T` be the Trie count, `V` the model vocabulary size, and `a`, `b`, `c` the
three SID token IDs.

| Tensor in `constraint_table_v2` | Contents |
| --- | --- |
| `first_token_offsets` | `T + 1` offsets delimiting the first-token list for each Trie. |
| `first_token_ids` | Concatenated lists of legal first tokens (`a`). |
| `prefix1_offsets` | `T * V + 1` offsets. Row `trie_id * V + a` locates the legal second tokens. |
| `prefix1_values` | Concatenated lists of legal second tokens (`b`). |
| `prefix1_pair_keys` | Sorted keys of present pairs, encoded as `trie_id * V * V + a * V + b`. |
| `prefix2_value_offsets` | Boundaries of the third-token list for each stored pair. |
| `prefix2_values` | Concatenated lists of legal third tokens (`c`). |

Pair keys are `int64` and the other tensors are `int32`. Offsets address the
concatenated arrays. The Trie ID distinguishes identical token prefixes in
different catalogs. For a single-Trie file, the loader derives the root interval
`[0, len(first_token_ids)]`. The tensor payload is limited to 512 MiB, and the
device operators reject `max_top_k > 256`. See the
[table validation](../../../vllm_gr/constraints/table.py) and
[safetensors reader and writer](../../../vllm_gr/constraints/artifact.py).

## Request routing

At startup the engine obtains the loaded Trie count from the workers. The input
processor attaches one selector to each request item. EngineCore validates its
range before allocating a native request or worker session. The selection stays
with the request across all generation stages and parent-beam reordering. A
mixed-Trie batch can therefore share one model forward while applying different
catalog constraints to its rows. The selector identifies a Trie within the
table. The [reload contract](../feature/weight_update.md#online-catalog-replacement)
defines when a session can observe a new table version.

## Device execution

### CUDA

The constraint lookup addresses the selected root in the combined tables. With
one Trie it uses the single-root addressing path. When LM-head slicing is
active, the projection uses a continuous token-ID window spanning all stages of
all Tries. Slicing is not applied when tensor parallelism exceeds 1 and is
dropped when the computed window equals the full vocabulary. Legal candidate
selection uses the requested Trie, while log probabilities are normalized over
the computed window. Adding a catalog can widen that window and affect scores;
this is documented intent rather than a tested invariant. The
[CUDA backend](../../../vllm_gr/constraints/cuda_backend.py) implements
selection.

Fixed-width CUDA Decode can consume the existing vocabulary window in tiles
via the shared `gr.head_slice`, `gr.head_slice_min_rows`, and
`gr.head_slice_max_mb` settings. `0` disables tiling without disabling the
catalog vocabulary window. An explicit positive width skips the automatic row
threshold but not the eligibility, tile alignment or workspace checks. The
constrained reducer uses its own alignment, allowing an explicit width of 8192
for medium windows. It retains full-window FP32 logsumexp and canonical legal
candidate order. Its budget includes the logits tile, candidate storage and
normalization statistics. Unsupported projection dtypes, batch-invariant
execution, dynamic widths and windows without workspace savings use the native
projection and existing selector.

Sliced sampling runs outside native Forward CUDA Graphs. The CUDA runner
borrows a single ModelRunner workspace, not one workspace per cached batch adapter.
Smaller batches reuse the existing row capacity when the tile and candidate
geometry fit the configured budget. A table replacement or a slice-width
change may resize the workspace; model reload and shutdown release it.

Sampling reads the current concrete table and sizes candidate storage for it.
Catalog counts are not Triton specialization keys. A compatible replacement
prewarms the sliced kernels using temporary single-row scratch before
publication, with a device step and selectors for multi-Trie tables. If
prewarming fails, the Worker closes the candidate and keeps the previous table.

### Ascend

The loader creates a six-table view per Trie. A multi-Trie table is rebased;
a single-Trie table is returned unchanged. When stage vocabulary slicing is
enabled, the operator receives a second, compacted six-table set whose token
values are remapped through `searchsorted`, so it does not see model token IDs
on that path. The loader builds two shared prefix maps, for the first and
second SID positions, plus three stage token-ID tables, all from the union of
the Tries.

Stage vocabulary is optional. `_build_constraint_stage_vocab` returns `None` when it
cannot shrink the vocabulary, and the backend falls back to full-vocabulary
selection when the active logits width does not match the stage vocabulary.
The [NPU backend](../../../vllm_gr/platforms/npu/candidates.py) receives one
host Trie ID per physical row in `select_for_rows`, avoiding a device readback.
With compact logits, it groups separated runs of the same Trie into one
`rec_constrained_topk` call and restores the original row order in the result.
Already grouped rows and full-vocabulary logits use contiguous slices.
Selection runs outside the captured model forward. Scores are normalized over
legal candidates at the current prefix.

### MLU

The [MLU backend](../../../vllm_gr/constraints/mlu_backend.py) runs the
three-stage selection in eager PyTorch on a single `constraint_table_v1` Trie.
MLU Beam uses full-vocabulary logits without LM-head slicing. The Trie limits
which tokens can enter Top-K, but `score_selected_tokens()` computes their log
probabilities using the logsumexp over the entire vocabulary. Ascend instead
normalizes each row over the legal continuations of its current prefix. This
can change both cumulative scores and rankings across parent beams, even when
the legal tokens are identical on both platforms.

Each row is padded to the larger of `K` and the maximum branching factor of
any prefix at that stage of the Trie. The selector masks padding, stably sorts
the entire row by descending score, and then takes the first `K` entries.
Equal-scoring legal tokens retain their canonical ascending token-ID order.
Temporary candidate memory and sorting work therefore follow the padded width,
not just the number of children of the active prefixes.

### CPU

The [CPU backend](../../../vllm_gr/constraints/cpu_backend.py) is a host-table
backend that follows the shared full-window scoring contract. It is not a
reference for NPU log probabilities, because the fused NPU operator normalizes
over the legal candidate set.

## Per-request SID exclusions

CUDA reports [`excluded_sids`](../../configuration/constraint_tables.md#excluding-sids-per-prompt)
support only with `gr.enable_sid_exclusions: true` on a deployment that can
enforce lists. Each layer checks what it can know:

- The frontend sorts each prompt's list and drops repeats, and refuses a
  token outside the model vocabulary, naming the prompt and entry as the
  client sent them. The batch contract checks every list it receives: a
  C-contiguous 2-D int32 array of 1 to 4,096 non-negative rows in strictly
  ascending order.
- Admission runs before any worker state changes. Shared admission checks what
  any platform that takes lists needs: three-token SIDs and every token below
  the vocabulary size, again on the engine side, where the caller's prompt
  index is not known. CUDA then checks what its kernels need: table mode and
  a vocabulary of at most `2**21 - 1` tokens. A SID that the
  catalog does not hold is legal and ignored.
- The CUDA Beam runner builds the session's
  [exclusion table](../../../vllm_gr/v1/worker/cuda/sid_exclusions.py) from
  its own copy of the lists, on the stream its kernels use, before it claims
  the worker; the build checks the 21-bit key bound again. The runner drops the
  table on release. At SID step 2 it writes `-inf` at each row's banned
  children, then runs the same fused selector as a session without lists.
  After the selector it drops banned picks and restores the kept picks'
  full-window log probabilities. Both launches run eagerly after any graph
  replay and never synchronize with the host.
- At session start, the runner looks the lists up in the catalog's
  [sorted SID keys](../../../vllm_gr/constraints/sid_lookup.py) and warns about
  SIDs it does not hold. The keys are a host copy, built where admission takes
  lists, at load and for each reload candidate. After a warning, the worker
  skips the lookup for a minute. The lookup never changes a result.
- Selection and constraint metadata never see the lists. A
  session without them builds no table and launches no exclusion kernel. Where
  admission takes lists, workspace setup compiles every exclusion kernel
  variant once per worker, so no session or catalog reload compiles one.

The mask needs materialized step-2 logits. The streamed constrained head and
the sliced LM head never produce them, so at step 2 an excluding session
computes its logits window at once instead. Steps 0 and 1 keep both heads.

A prompt whose own list removes every step-2 candidate ends with no beam. The
runner reads that from the result payload the host already receives, on the
fixed-width and dynamic-width paths alike, and fails the request with
`excluded_sids_emptied_prompt`, naming the first such prompt. The frontend
answers it with a 400, and the engine keeps serving. A session that reaches
its last stage without applying its list fails with `excluded_sids_not_applied`
rather than return results that were never checked.

## Reload and retention

The [online catalog replacement contract](../feature/weight_update.md#online-catalog-replacement)
defines compatibility, version immutability, publication, and reclamation.
The worker implementation is [VersionedConstraintTable](../../../vllm_gr/constraints/versioned_table.py).

## Validation

| Test | Coverage |
| --- | --- |
| [Table tests](../../../tests/constraints/test_table.py) | Tensor layout, offsets, pair keys and payload limits. |
| [Artifact tests](../../../tests/constraints/test_artifact.py) | Safetensors round trips and multi-Trie metadata. |
| [Ascend candidate tests](../../../tests/ascend/test_candidates.py) | Per-row Trie selection, grouped dispatch and legal-set scores. |
| [CUDA admission tests](../../../tests/platforms/test_admission_platform_policy.py) | The `excluded_sids` opt-in and each CUDA admission check. |
| [SID lookup tests](../../../tests/constraints/test_sid_lookup.py) | Listed SIDs that the catalog lacks, and the warning about them. |
| [CUDA Beam runner tests](../../../tests/kernels/test_beam_stage_runner_gpu.py) | `excluded_sids` at SID step 2: graphs, dynamic and wide widths, sliced windows, mixed batches, emptied prompts and warm-up. |

## Source map

| File | Responsibility |
| --- | --- |
| [Table validation](../../../vllm_gr/constraints/table.py) | Tensor shapes, offsets, pair keys and limits. |
| [Artifact I/O](../../../vllm_gr/constraints/artifact.py) | Reads and writes single- and multi-Trie safetensors. |
| [CUDA backend](../../../vllm_gr/constraints/cuda_backend.py) | CUDA lookup, slicing and selection. |
| [Ascend candidates](../../../vllm_gr/platforms/npu/candidates.py) | Per-Trie views, rebasing, stage vocabulary and row routing. |
| [SID exclusions](../../../vllm_gr/ops/cuda/sid_exclusions.py) | `excluded_sids` table, step-2 mask and rescore. |
| [Step-2 exclusions](../../../vllm_gr/v1/worker/cuda/sid_exclusions.py) | One Beam session's exclusion table, row maps and mask buffers. |
| [SID lookup](../../../vllm_gr/constraints/sid_lookup.py) | The warning about listed SIDs that the catalog lacks. |
| [CPU backend](../../../vllm_gr/constraints/cpu_backend.py) | Host-table selection and the shared scoring contract. |
