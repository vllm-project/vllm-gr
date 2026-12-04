# Cambricon MLU installation

The built-in MLU backend targets the Cambricon MLU580 and the pinned vendor
runtime in [RFC #603](https://github.com/vllm-project/vllm-gr/issues/603).
Native generation uses the vendor Worker, ModelRunner V2, Attention and
BatchQueue. The OneRec smoke uses BF16, one prompt, fixed Beam width four
and three generated SID tokens between the configured markers.

## Runtime

Start with Cambricon PyTorch Container `v26.10.0` on the target MLU host. Use
the Python 3.11, Torch `2.14.0` and `torch-mlu` `1.35.1+torch2.14.0` image
variant with its NeuWare userspace. Follow the vendor order for CNNL Extra,
the companion wheels and the paired `vllm`
`0.33.0+mlu0.18.0.pt214` and `vllm-mlu` `0.18.0+vllm0.33.0.pt214` wheels in
the same environment. Install `torch_mlu_ops` `1.15.1+torch2.14.0` for this
candidate. The P0 probe records the imported builds, native ABI and device
primitive results. [Runtime setup and provenance](../../../tools/mlu/README.md).

On a host without Docker, use a Forge image imported from the same archive,
or an isolated Python 3.11 environment using the matching vendor wheels and
NeuWare libraries. The wheel environment can establish its own runtime ABI
and operator evidence. Record its provenance separately from the container
image digest.

## Install vLLM-GR

Install into the prepared vendor Python 3.11 environment. The MLU target
packages the backend in `vllm-gr` and keeps the vendor PyTorch and vLLM
distributions supplied by the environment.

```bash
VLLM_GR_TARGET_DEVICE=mlu python -m pip install -e . --no-build-isolation
```

For an installed-wheel check, build the single `vllm-gr` wheel with the same target
and install it into the prepared environment.

```bash
VLLM_GR_TARGET_DEVICE=mlu python -m pip wheel --no-deps --no-build-isolation . --wheel-dir dist
python -m pip install dist/vllm_gr-*mlu-py3-none-any.whl
```

Follow the [CLI patch instructions](../../cli/README.md#enable-gr-dispatch) to
enable `--gr` on Cambricon vLLM. Validate the selected native runtime with
`vllm check-env --gr`.

## OneRec installed-wheel smoke

Use the verified local [OneRec-1.7B snapshot](https://huggingface.co/OpenOneRec/OneRec-1.7B/tree/cc4d0b5b7294ecf75e40be1c77fa6b7d284bb84b).
Set `ONEREC_MODEL` to its local path and `MLU_IMAGE_DIGEST` to the prepared
image digest. The command uses the installed wheel from outside the checkout
and writes its evidence under `MLU_REPORT_DIR`.

```bash
export MLU_IMAGE_DIGEST
bash tools/mlu/run_release_smoke.sh onerec "$ONEREC_MODEL" 4 "$MLU_REPORT_DIR"
```

This command checks native and GR Worker startup, offline ranking and scores,
standard `vllm serve --gr` with sequential and concurrent requests, and
request cancellation and failure recovery. The public fixture has four SIDs.
Set `MLU_SMOKE_GRAPH_MODE=decode` or `combined` on the same command to
qualify Decode or Prefill-plus-Decode graph execution. The eager and graph
smokes select paged Decode for this OneRec profile. Find the individual
reports and effective settings in the run's `summary.json`.

For serving with your own OneRec Video table, follow the
[catalog and request walkthrough](../../user_guide/onerec_quickstart.md)
and use the runtime settings below. Quality evaluation with labeled Video
data and wider release profiles have separate gates.

Run the Video-100 accuracy gate with an authorized local `benchmark_data`
directory containing the Video test parquet and `sid2pid.json`.

```bash
VLLM_GR_TEST_MODEL="$ONEREC_MODEL" \
  VLLM_GR_BENCHMARK_DATASET=/path/to/benchmark_data \
  python -m pytest --run-slow -m 'l4 and mlu_test' tests/e2e/test_onerec_video_benchmark.py
```

The gate evaluates 100 prompts with BF16 native Decode at `W=K=128`, both
offline and over `/v1/completions`. It reports pass@1, pass@32, Recall@32 and
elapsed time. Without an explicit dataset directory, it checks the local
Hugging Face cache for the required files.

## Constraint operator

The operator accepts `constraint_table_v1` and `constraint_table_v2`. Select
one Trie per prompt with `trie_ids=[index]` in `GRLLM.beam_search()` or
`"vllm_xargs": {"trie_ids": [index]}` in an HTTP completion. If omitted, the
request uses Trie 0. The engine validates the index against the loaded table.
It keeps the uploaded table, prefix lookup, legal Top-K and FP32 scoring on
the device. The full model vocabulary participates in normalization. Stable
sorting preserves canonical token order on ties, and an explicit validity
mask represents available catalog entries independently of the score.

Use three effective generation steps with a Catalog and choose the deployment's
maximum Beam width from `1`, `4`, `32` and `128`. Requests can set
`dynamic_beam_widths` and `per_parent_beam_widths` to vary the retained width
and candidate width by stage, within the configured capacities. Set
`gr.constraint_table.max_top_k` to cover the request's effective candidate
width. An underfilled catalog can return fewer valid results. Set
`gr.constraint_mode: none` to search the full vocabulary for one to three
steps without loading a Catalog. Configure
the native batch token budget for the physical Decode rows and available KV
memory. Validate correctness and memory for each model and width before
deployment.

## Atomic Beam batches

For W4, W32 and W128, set `gr.beam_batch_sizes: [1, 2, 4]` and
`gr.mlu_paged_decode: true`. Add entries up to `8` for larger batches.
The native Prefill runs for the full batch and
records cache progress. Root scores use single-request cold geometry. Each
Decode stage seeds one native prefix per prompt and packs compatible suffixes
across prompts in bounded groups. Short batches can mix lengths in one
forward. Longer groups use each prompt-plus-suffix extent to retain native
BF16 geometry, and the runner uses independent native scoring above the
qualified packed limit.

Set `max-num-seqs` to at least the largest configured batch size.
The `max-num-batched-tokens` budget must cover
both the sum of the batched prompt tokens and the largest `B * W` Decode stage.

Pass two or four prompts together to `GRLLM.beam_search()`, or send one
`/v1/completions` call with a prompt array of that length. The prompts can
have different token lengths and select different Tries from the same table.
The response preserves prompt order and each prompt's Beam ranking. If a
member fails, the caller receives one batch failure identifying that member.
Dedicated HTTP calls continue to use their own Beam sessions.
Ordinary vLLM requests can share the engine. The scheduler drains an
ordinary running group before admitting a GR session, then returns to the
ordinary queue after the GR session retires.

For a Catalog update on a single-worker engine, pause and drain the service,
reload the compatible table with its new version, and resume. A failed
load keeps the previously active table.

## Tensor parallel and INT4 AWQ

Use a single-request eager Qwen3 profile with `gr.beam_batch_sizes: [1]`
for BF16 tensor parallelism at TP=2 or for a single-card INT4 AWQ checkpoint.
Use the vendor `awq_mlu` quantization backend and BF16 activations for AWQ.
The validated profiles use W4. The same engine requires TP=1 for Catalog
reload, and the TP=2 profile uses BF16 weights.

## Wide eager Beam scoring

By default, widths 32 and 128 score each active continuation with the native
BF16 single-request cold Prefill kernels and a reusable KV workspace. A hit in
the engine's prefix cache still follows the native request lifecycle. The
score for that hit is recomputed in the same cold geometry as a miss. The
stable score and ordering therefore follow the ordinary cold vLLM reference
for the model. Catalog scoring still normalizes over the entire vocabulary
and accumulates in FP32.

The default recomputes the prompt per active continuation. Opt in to paged
Decode to share the prefix across suffixes in each eager Decode stage.

Set `gr.mlu_streaming_head: true` to bound the logits workspace for W32 or
W128 Catalog Beam Decode on unquantized Qwen3 at TP=1. Eligible Decode waves
compact the legal candidates before merging the wave results. Small waves
use one vocabulary projection. Larger waves split the vocabulary to bound
temporary storage and accumulate full-vocabulary normalization in FP32.
The runner retains the native
projection for unsupported execution shapes, processors, or temperatures.
Prefill keeps the native head. The option defaults to `false`.

## gRPC serving

Install the existing `grpc` extra in the prepared MLU environment. The extra
requires Protobuf `>=7.35.1,<8` and upgrades the older version in the vendor
image.

```bash
VLLM_GR_TARGET_DEVICE=mlu python -m pip install -e ".[grpc]" --no-build-isolation
```

Use the configured BF16 eager Beam profile with the same model and table
used for HTTP. With the CLI dispatch patch installed, start the gRPC server
on loopback.

```bash
VLLM_USE_V2_MODEL_RUNNER=1 VLLM_WORKER_MULTIPROC_METHOD=spawn \
  vllm serve "$QWEN3_MODEL" --gr --grpc --host 127.0.0.1 --port 50051 \
  --config "$MLU_W4_CONFIG"
```

The MLU580 smoke tested Qwen3-0.6B with `B=1`, `W=K=4` and three generated
tokens using both single- and multi-Trie tables. Send one tokenized prompt
per `GenerateBatch` call for this profile. The optional `trie_id` selects
a Trie from the loaded table and defaults to 0. See the
[gRPC request format](../../serving/grpc.md#protocol-and-input-handling).

The OneRec V2 gRPC path also accepts atomic `GenerateBatch` calls for the
configured batch sizes. OneRec-1.7B was checked at W4, W32 and W128 with
two and four prompts per call. The reply contains standard Beam columns.

## Paged Beam Decode

Set `gr.mlu_paged_decode: true` to opt in to shared paged KV for Beam Decode.
The option defaults to `false` and supports maximum widths of 4, 32, or 128 on
the Qwen3 architecture, including OneRec. Use BF16,
`VLLM_USE_V2_MODEL_RUNNER=1`, and native `enforce-eager: true`.

W4 reads the prompt and retained private suffix in one attention call.
For W32 and W128, each stage builds the cold reference prefix once, with
the prompt length plus the current suffix length as the dense forward shape.
Groups of suffixes share its full pages. The partial prompt page and suffix
use private pages. Each group uses the same dense forward shape as the cold
reference, and paged causal attention visits only its real suffix queries.
Wide paged Decode recomputes both private suffix tokens at the
second stage. On prefix-cache hits, root scores still use a cold replay.
Stages with one live continuation also use the single-request replay.
Stages with at most 64 tokens of prompt plus suffix use paged attention.
Above 64 tokens, the runner keeps one packed prefix per layer
and materializes each batch's contiguous K/V inputs into reusable staging
for the native packed attention kernel. With 16 query heads, 8 KV heads,
and a head size of 128, stages from 161 through 511 tokens limit each
Attention call to eight continuations. The staging buffer retains the
2,048-token capacity for shorter profiles and grows to hold those eight
continuations where needed. From 192 tokens onward, these
calls use the native Prefill query length with zeros in the prompt query
rows and real queries in the suffix rows. The runner only uses the suffix
outputs. This preserves the BF16 scores and ranks from native Prefill on
the qualified MLU580 runtime. At 512 tokens and above, scoring uses the
native single-request geometry. Models with other head layouts use native replay
above 160 tokens.

The Worker sizes the workspace from `max-model-len` and reserves it before
automatic native KV sizing. An explicit `kv-cache-memory-bytes` still sets the
native KV allocation. Allow device memory for the paged workspace in addition
to that allocation. For OneRec, the W4 workspace uses about 56 MiB at
`max-model-len=256`. Wide profiles also reserve the native cold replay
workspace, private suffix pages for one short group, and a packed prefix
and staging buffer for longer sequences. A maximum length of 192 tokens
or more also reserves one shared query and output tile for long Attention.

## GR Graph execution

The MLU graph profiles use the native eager ModelRunner V2 with a GR-owned
model-forward graph. Set `gr.beam_graph_enabled: true` to opt in to Decode
graphs, and set `gr.prefill_graph_enabled: true` to add Prefill graphs. Use
BF16 and a Qwen3 architecture. With paged Decode, W32 and W128 support
`max-model-len` up to 1024. W4 supports up to 256 with paged Decode or
the single-request private-KV path.
Set both graph flags to `false` for the eager profile. The graph captures
exclude LM-head projection, candidate selection and private KV reorder.

The single-request W4 path caches both suffix steps for up to four exact
prompt lengths. The packed path caches scorer shapes and reuses fixed device
buffers for replay. Wide Decode can also replay eligible native scoring
for long requests that exceed the packed KV range. Prefill caches compatible
variants of cold and cached query metadata. A new layout can use eager
execution while the runner qualifies it for capture and may continue to use
eager when its metadata is unsuitable. For performance comparisons, use
identical prompts and keep graph capture warmup out of the timed samples.

Run the standalone checks from the GR checkout in an MLU Python environment
with Torch, torch_mlu, NumPy and the GR Python dependencies available.

```bash
python -m pytest -m mlu_test tests/constraints/test_mlu_backend.py
```

The test covers all three table stages, int64 lookup, invalid prefixes,
sparse results, score ties and non-finite logits. Record the actual runtime
versions with each result. Follow the RFC's native startup, Attention/KV,
dispatch and retirement gates before exposing `GRLLM.beam_search()` or HTTP
on MLU.
