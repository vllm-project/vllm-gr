# Cambricon MLU installation

The built-in MLU backend targets the Cambricon MLU580 and the pinned vendor
runtime in [RFC #603](https://github.com/vllm-project/vllm-gr/issues/603).
Native generation uses the vendor Worker, ModelRunner V2, Attention and
BatchQueue. The OneRec smoke uses BF16, one prompt, fixed Beam width four
and three generated SID tokens between the configured markers.

## Runtime

Use the qualified [Cambricon runtime versions](../installation.md#mlu-runtime)
with Python 3.11 and the matched NeuWare userspace and driver. Install both
vendor vLLM distributions and Torch-MLU Ops in the same environment before
installing GR. The [runtime qualification probe](../../../tools/mlu/README.md)
checks the installed builds, native interfaces and device primitives.

Use a prepared Cambricon environment on the target host. Record the runtime
and driver versions used for the smoke.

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
```

Set `MLU_GR_WHEEL` to the resulting wheel and install it into the prepared
environment.

```bash
python -m pip install --no-deps --force-reinstall "$MLU_GR_WHEEL"
```

Follow the [CLI patch instructions](../../cli/README.md#enable-gr-dispatch) to
enable `--gr` on Cambricon vLLM. Validate the selected native runtime with
`vllm check-env --gr`.

## OneRec installed-wheel smoke

Use the verified local [OneRec-1.7B snapshot](https://huggingface.co/OpenOneRec/OneRec-1.7B/tree/cc4d0b5b7294ecf75e40be1c77fa6b7d284bb84b).
Set `ONEREC_MODEL` to its local path and `MLU_REPORT_DIR` to the report
directory. The command starts the installed wheel from outside the checkout.

```bash
bash tools/mlu/run_release_smoke.sh onerec "$ONEREC_MODEL" 4 "$MLU_REPORT_DIR"
```

This command checks native and GR Worker startup, offline ranking and scores,
standard `vllm serve --gr` with sequential and concurrent requests, and
request cancellation and failure recovery. The public fixture has four SIDs.
Set `MLU_SMOKE_GRAPH_MODE=decode` or `combined` on the same command to
qualify Decode or Prefill-plus-Decode graph execution. The eager and graph
smokes select paged Decode for this OneRec profile. Each mode first verifies
that vLLM-GR and its MLU platform module are imported from the installed wheel.
Find the verified paths in `installed_origin.json` and the report index and
effective settings in `summary.json`.

Set `MLU_SMOKE_AUTO_KV_BUDGET=1` to exercise automatic KV sizing in either
Decode mode. Set `MLU_SMOKE_PAGED_DECODE=0` to select split Decode. The Beam
probes omit the explicit KV budget, and the script disables startup plan
reuse. It checks the selected mode's reservation in `offline.log` against
the allocated Beam workspace and records the byte count in `summary.json`.

For serving with your own OneRec Video table, follow the
[catalog and request walkthrough](../../../examples/offline_inference/beam_search/README.md#prepare-the-onerec-video-task-catalog)
to prepare a compatible table.

### Custom OneRec table

Save this single-request eager profile as `onerec-mlu.yaml`. Replace the
table path and the two digest placeholders with the path and values from the
compiler. Keep the `sha256:` prefix once on each digest.

```yaml
attention-config:
  backend: CUSTOM
dtype: bfloat16
enforce-eager: true
max-model-len: 256
gr:
  worker_decision: true
  beam_batch_sizes: [1]
  head_slice: 0
  beam_width: [4, 4, 4]
  candidate_width: [4, 4, 4]
  max_decode_steps: 3
  constraint_mode: table
  constraint_table:
    backend: platform
    format: constraint_table_v1
    path: /absolute/path/to/constraint_table.safetensors
    max_top_k: 4
    digests:
      artifact: sha256:REPLACE_WITH_ARTIFACT_DIGEST
      tokenizer: sha256:REPLACE_WITH_TOKENIZER_DIGEST
```

```bash
vllm serve "$ONEREC_MODEL" --gr --config onerec-mlu.yaml
```

Quality evaluation with labeled Video data and wider release profiles have
separate gates.

## Constraint operator

The operator accepts the canonical single-Trie `constraint_table_v1` ABI.
It keeps the uploaded table, prefix lookup, legal Top-K and FP32 scoring on
the device. The full model vocabulary participates in normalization. Stable
sorting preserves canonical token order on ties, and an explicit validity
mask represents available catalog entries independently of the score.

The fixed-width Beam profiles use one prompt and three effective
generation steps. Start installed-wheel validation at width four. Set all three
entries in `gr.beam_width` and `gr.candidate_width` to the same value and set
`gr.constraint_table.max_top_k` to that value. Set `gr.result_width` to a
positive count within the chosen width to return fewer results. Configure
the native batch token budget for the physical Decode rows and available KV
memory. Validate correctness and memory for each model and width before
deployment.

## Paged Beam Decode

Opt in to single-pass paged attention with the MLU backend option
`gr.backend_options.mlu.paged_decode`.

```yaml
gr:
  backend_options:
    mlu:
      paged_decode: true
```

The pinned TMO call indexes one pair of K and V tensors through a block table.
The current paged path mirrors complete native prompt pages into its workspace
once per request, including on a prefix-cache hit. All beams in that request
share the mirrored pages and have separate tail pages in the same workspace.
Each Decode call normalizes the prefix and the suffix together and skips the
log-sum-exp output. With the default split storage, the shared prompt remains
in native KV and the private suffix lives in a separate pool. The Attention
backend stages complete prompt pages once per layer in a reusable one-layer
workspace and copies only the partial page and private tokens per Beam. The
Worker reserves this workspace alongside the private suffix before automatic
native KV sizing.

On a prefix-cache hit with one uncached final prompt token, GR Prefill uses
native paged FlashAttention and unfused Q/K normalization and RoPE. This
keeps the cache hit and matches the cold Prefill rounding path.

The option defaults to `false` and requires the fixed `W=K=4` Beam profile on
the Qwen3 architecture, including OneRec. Use BF16 and native `enforce-eager: true`.

The Worker sizes the workspace from `max-model-len` and reserves it before
automatic native KV sizing. An explicit `kv-cache-memory-bytes` still sets the
native KV allocation. Allow device memory for the paged workspace in addition
to that allocation. The offline smoke reports its persistent workspace size.

## GR Graph execution

Set native `enforce-eager: true` for every MLU Beam profile. The GR graph
profiles capture model forwards from the native eager ModelRunner V2. Both GR
switches default to `false` on MLU. For a graph-free run, omit both switches
or set both to `false`. Set `gr.beam_graph_enabled: true` to enable Decode
graphs. To add Prefill graphs, set `gr.prefill_graph_enabled: true` and keep
Decode graphs enabled. The graph profiles require BF16, a Qwen3 architecture,
`W=K=4` and `max-model-len` of at most 256. The graph captures exclude LM-head
projection, candidate selection and private KV reorder.

On vLLM-MLU 0.18.1, the vendor graph wrapper uses the native batch descriptor
and bypasses capture in eager mode. The native descriptor does not distinguish
the two Beam suffix slots. GR owns these Decode captures and refreshes the
stage-specific static inputs before replay. The vendor runner still builds
Prefill inputs and attention metadata. GR wraps its model forward for the
scope of that Prefill and delegates positional calls to the original forward.

Decode caches both suffix steps for up to four exact prompt lengths. Prefill
tracks cold and cached query spans separately. If the native Prefill metadata
layout changes, the runner uses eager Prefill for that request and reports the
fallback. The first occurrence of a shape includes capture overhead. For
performance comparisons, use identical prompts and keep capture warmup out of
the measured request samples.

Run the standalone checks from the GR checkout in an MLU Python environment
with Torch, torch_mlu, NumPy and the GR Python dependencies available.

```bash
python -m pytest -m mlu_test tests/constraints/test_backend_mlu.py
```

The test covers all three table stages, int64 lookup, invalid prefixes,
sparse results, score ties and non-finite logits. Record the actual runtime
versions with each result. Follow the RFC's native startup, Attention/KV,
dispatch and retirement gates before exposing `GRLLM.beam_search()` or HTTP
on MLU.
