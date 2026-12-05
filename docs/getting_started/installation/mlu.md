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

## Constraint operator

The operator accepts the canonical single-Trie `constraint_table_v1` ABI.
It keeps the uploaded table, prefix lookup, legal Top-K and FP32 scoring on
the device. The full model vocabulary participates in normalization. Stable
sorting preserves canonical token order on ties, and an explicit validity
mask represents available catalog entries independently of the score.

Each installed Beam profile uses one prompt, three effective generation
steps and one static width chosen from `1`, `4`, `32` and `128`. Set all three
entries in `gr.beam_width` and `gr.candidate_width` to the same value and set
`gr.constraint_table.max_top_k` to that value. Set `gr.result_width` to a
positive count within the chosen width to return fewer results. Configure
the native batch token budget for the physical Decode rows and available KV
memory. Validate correctness and memory for each model and width before
deployment.

## Paged Beam Decode

Set `gr.mlu_paged_decode: true` to opt in to single-pass paged attention for
Beam Decode. The kernel reads the shared prompt pages and the private suffix
in the same attention call. The option defaults to `false` and requires the
fixed `W=K=4` Beam profile on the Qwen3 architecture, including OneRec. Use
BF16, `VLLM_USE_V2_MODEL_RUNNER=1`, and native `enforce-eager: true`.

The Worker sizes the workspace from `max-model-len` and reserves it before
automatic native KV sizing. An explicit `kv-cache-memory-bytes` still sets the
native KV allocation. Allow device memory for the paged workspace in addition
to that allocation. OneRec uses about 56 MiB for the workspace at
`max-model-len=256`.

## GR Graph execution

The MLU graph profiles use the native eager ModelRunner V2 with a GR-owned
model-forward graph. Set `gr.beam_graph_enabled: true` to opt in to Decode
graphs, and set `gr.prefill_graph_enabled: true` to add Prefill graphs. Use
BF16, a Qwen3 architecture, `W=K=4` and `max-model-len` of at most 256. Set
both graph flags to `false` for the eager release profile. The graph captures
exclude LM-head projection, candidate selection and private KV reorder.

Decode caches both suffix steps for up to four exact prompt lengths. Prefill
tracks cold and cached query spans separately. If the native Prefill metadata
layout changes, the runner uses eager Prefill for that request and reports the
fallback. The first occurrence of a shape includes capture overhead. For
performance comparisons, use identical prompts and keep capture warmup out of
the measured request samples.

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
