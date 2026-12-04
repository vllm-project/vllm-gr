# MLU runtime verification

## Prepare the target runtime

Use the Cambricon PyTorch Container `v26.10.0` variant for Debian `12.7`
and Python `3.11`. Use the following runtime versions on MLU580.

| Component | Version |
| --- | --- |
| PyTorch | `2.14.0+cpu` |
| Torch-MLU | `1.35.1+torch2.14.0` |
| Cambricon build of vLLM | `0.33.0+mlu0.18.0.pt214` |
| Cambricon native vLLM integration | `0.18.0+vllm0.33.0.pt214` |
| `torch-mlu-ops` | `1.15.1+torch2.14.0` |
| CNNL Extra | `2.5.4-1` |
| CNIXL | `1.3.0` |
| `compressed-tensors` | `0.20.1+mlu0.2.0` |
| Triton | `3.4.0+mlu2.1.4` |
| Transformers | `5.19.0` |

Set `MLU_IMAGE_ARCHIVE` to the local path of the approved image archive.
On a host with Docker and a compatible driver, load it with the following
command.

```bash
docker load --input "$MLU_IMAGE_ARCHIVE"
```

Start the image with access to the MLU device and host driver. Activate the
vendor Python environment and set the variables below to the local paths of
the approved packages. Install CNNL Extra first, then the companion wheels
and the vLLM pair. The `dpkg` step requires root inside the image. Use the
CNToolkit already present in the image.

```bash
dpkg -i "$MLU_CNNL_EXTRA_PACKAGE"
python -m pip install --no-index --no-deps "$MLU_CNIXL_WHEEL"
python -m pip install --no-index --no-deps "$MLU_COMPRESSED_TENSORS_WHEEL"
python -m pip install --no-index --no-deps "$MLU_TRITON_WHEEL"
python -m pip install --no-index --no-deps "$MLU_VLLM_WHEEL"
python -m pip install --no-index --no-deps "$MLU_VLLM_INTEGRATION_WHEEL"
python -m pip install --no-index --no-deps "$MLU_OPERATORS_WHEEL"
python -m pip check
```

The vLLM wheel metadata retains the upstream requirement
`compressed-tensors==0.17.0`. The vendor installation sequence supplies
`compressed-tensors` `0.20.1+mlu0.2.0`, which conflicts with that declaration.
Keep the supplied build and original wheel metadata. Record the conflict and
any other dependency errors in the P0 evidence, along with the exact installed
versions and their local build suffixes. If `pip check` fails to parse a vendor
wheel tag, record the error and compare the installed distribution versions
with the wheel's declared requirements.

This vendor Worker requires ModelRunner V2. Set `VLLM_USE_V2_MODEL_RUNNER=1`
for native model runs.

For an environment without Docker, use the imported image on the target
platform or an isolated Python 3.11 environment with the same wheel builds and a
compatible native SDK and host driver. This route can produce evidence for
the installed runtime. Record a wheel-only run separately from a run using the
vendor image with its recorded digest.

## Run the probe

Run the standalone probe using the prepared Python 3.11 environment.
It records distribution and import
versions, the module paths Python loaded, native vLLM platform lineage and
available EngineCore, Scheduler, Executor, KV allocator and Attention
selector signatures. The probe checks the Torch `2.14.0` release and requires
the exact local build suffixes on `torch-mlu`, `vllm`, `vllm-mlu`,
`torch-mlu-ops` and Triton. It records the available distribution and module
versions.

From the repository root, supply the actual deployment digest and source
revisions when known.

```bash
python tools/mlu/probe_runtime.py \
  --image-digest "$MLU_IMAGE_DIGEST" \
  --vllm-revision "$VLLM_REVISION" \
  --vendor-revision "$VLLM_MLU_REVISION" \
  --source-archive-sha256 "$MLU_SOURCE_ARCHIVE_SHA256" \
  > mlu-p0.json
```

These arguments annotate the report with caller-provided provenance.
For the deployed Worker, Runner and Attention backend, add `--worker`,
`--runner` and `--attention` with the native `MODULE:CLASS` symbols from the
vendor runtime or its startup log. Record the effective V2 runner class from
native startup on the candidate profile. The probe inspects class imports and
records the available input preparation methods.
Omitted classes appear as `not_requested`.

Add `--device-ops --device-index 0` to check small inputs on one visible MLU.
The checks cover BF16-to-FP32 logsumexp, bool validity, int32 masking, int64
lookup, repeated-parent BF16 gather and stable sorting with ties. Each
check verifies the result's dtype and MLU placement before copying it to
the host for comparison with expected values. Use a separate device trace to
establish operator dispatch and transfer behavior.

Add `--host-staging` to check two pinned host receipts on independent producer
and copy streams. The copy stream waits for the matching producer event and
the host reads each receipt after its copy event completes. Record native
BatchQueue overlap and teardown separately using the loaded vendor runtime.

The probe writes one JSON report to stdout and sends runtime diagnostics to
stderr. Exit status 1 flags a failed environment check, an unresolved
requested class, a failed requested primitive or an error collecting the
report. Review per-symbol and per-method reports for ABI coverage, including
missing methods and unavailable signatures. P0 also requires driver and SDK
evidence, native OneRec load and generation, native attention and KV
allocation, and BatchQueue receipt and retirement traces.

## Verify native model and Attention behavior

Run the model probe on a verified local snapshot with ModelRunner V2. Record
the model revision and the tokenizer and weights hashes with its output.

```bash
VLLM_USE_V2_MODEL_RUNNER=1 HF_HUB_OFFLINE=1 \
  PYTHONPATH="$PWD/tools/mlu" \
  python tools/mlu/probe_native_model.py \
  --model "$ONEREC_MODEL" --profile onerec --revision "$ONEREC_REVISION"
```

The native Worker extension records tensor metadata only. It checks cold and
cached three-token generation, tied embeddings and the full-vocabulary logits
shape on the MLU. Use `--profile qwen3` with the corresponding snapshot.

```bash
python tools/mlu/probe_attention.py --widths 1 4 32 128
```

The Attention probe compares the vendor paged Prefill and split Decode with
a dense FP32 reference on the same MLU. Split Decode uses shared `LBHNC`
prefix pages, each Beam's private suffix, and FP32 LSE merge. Memory figures
include the reference calculation. Establish model capacity and support for
each width with integrated model tests.

## Verify Qwen3-0.6B GR Beam

Use the installed in-tree MLU wheel and run from outside the source checkout.
Set `QWEN3_MODEL` to the verified local Qwen3-0.6B snapshot directory and
`MLU_TOOLS` to the checkout's absolute `tools/mlu` directory.

```bash
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1
PYTHONPATH="$MLU_TOOLS" python "$MLU_TOOLS/probe_gr_beam.py" --model "$QWEN3_MODEL" \
  --native-reference --exercise-failure > qwen3-mlu-offline.log &&
  tail -n 1 qwen3-mlu-offline.log > qwen3-mlu-offline.json
```

The offline probe uses one prompt, Beam width four, candidate width four, three
generated tokens and an eager BF16 runtime. The fixture branches from one
first token and checks legal paths, ranking, Prefill work at a 16-token cache
boundary, explicit retirement and native request removal. The native reference
uses ordinary Qwen3 full-vocabulary logits. The failure case masks the Prefill
logits for one request, checks the typed error, and reruns the valid request
after release.

```bash
python "$MLU_TOOLS/probe_gr_beam_http.py" --model "$QWEN3_MODEL" \
  --offline-report qwen3-mlu-offline.json
```

The HTTP probe launches the vendor vLLM 0.33 `serve` command on a loopback
port and passes the profile through `additional-config`. The `--gr` command
switch requires the GR dispatcher in the native CLI. The probe rejects an
effective budget of two, then checks one sequential and two concurrent
single-prompt completions for the exact offline token ranks and finish reason.
`run_release_smoke.sh` collects reports using the standard patched CLI.
Use `MLU_SMOKE_FUNCTIONAL_ONLY=1` to run a public-fixture smoke without the
independent model-score gate. For a separate exact-rank run at a large Qwen3
width, set `MLU_SMOKE_QWEN_SEPARATED_CATALOG=1`.

For Qwen3 widths 32 and 128, pass `--width` and `--qwen-separated-catalog`
to both probes to check exact ranks on the four-path catalog at the selected
physical width. The default wider catalog fills all result slots and compares
scores by token path. The offline report records any rank inversions within
the observed BF16 score error intervals and rejects differences above `0.1`.

To isolate cache effects on the full W32 and W128 catalogs, run
`probe_qwen_matched_precision.py` with the same snapshot and `--width 32` or
`--width 128`. For the wide eager release profile, pass
`--canonical-cold-reference` to compare GR cache misses and cache hits with
the same independently executed cold native reference. The gate is `0.1`
maximum cumulative error, with no inversions of distinct reference scores.
The report verifies actual prefill hit counts and also records the score drift
between the ordinary native cold and warm kernels. The default comparison uses
native scores for the corresponding cache mode as a diagnostic. An
over-threshold run still writes the per-stage and per-path JSON report before
exiting with status 1.

Pass `--paged-decode --canonical-cold-reference` together to qualify wide
paged execution against the same gate.

## Verify OneRec-1.7B Video GR Beam

Use the [OneRec-1.7B snapshot](https://huggingface.co/OpenOneRec/OneRec-1.7B/tree/cc4d0b5b7294ecf75e40be1c77fa6b7d284bb84b)
at revision `cc4d0b5b7294ecf75e40be1c77fa6b7d284bb84b`. Set `ONEREC_MODEL` to
the local snapshot and `MLU_TOOLS` to this directory. The
[installed-wheel smoke command](../../docs/getting_started/installation/mlu.md#onerec-installed-wheel-smoke)
runs the native startup, paged eager offline, HTTP and lifecycle checks.
Use the individual probes below for debugging. From outside the source
checkout, run the installed `+mlu` wheel with the following smoke fixture.
Apply the [GR CLI patch](../../docs/cli/README.md#enable-gr-dispatch) before
starting the HTTP probe with `--gr-cli`.

```bash
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1
PYTHONPATH="$MLU_TOOLS" python "$MLU_TOOLS/probe_gr_beam.py" --profile onerec \
  --model "$ONEREC_MODEL" --exercise-failure > onerec-mlu-offline.log &&
  tail -n 1 onerec-mlu-offline.log > onerec-mlu-offline.json
python "$MLU_TOOLS/probe_gr_beam_http.py" --profile onerec --model "$ONEREC_MODEL" \
  --offline-report onerec-mlu-offline.json --gr-cli
```

The OneRec probe uses four SIDs from the repository's public Video examples.
It sets public `max_tokens=5`, with one generated path of three semantic tokens
per Beam between `<|sid_begin|>` and `<|sid_end|>`. Compact, full, and HTTP output
must agree on the complete paths. The offline report records the boundary token
IDs, prefix-cache work, and retirement.

Add `--native-reference` to the offline command to also score each path with
ordinary native full-vocabulary logits. The OneRec BF16 model check requires
exact rank and a maximum absolute cumulative logprob difference of `0.2`.
The Qwen3 fixture uses `0.1`. These tolerances apply to model-level comparisons
of native attention paths for cold and cached prompts.

Pass `--paged-decode` to both probes to enable single-call paged Decode at
`W=4`. The offline report checks that the Worker selected the paged KV pool.
Use `--native-reference` and `--exercise-failure` together to check both native
scores and request recovery on this profile.

Pass `--decode-graph` to both probes to test the `W=4` Decode Graph profile.
The offline probe checks one replay per Decode stage and zero replays for the
injected Prefill failure. It keeps the ordinary native score reference eager.
Add `--prefill-graph` to the same commands to check Prefill replay on both
a cold prompt and a prefix-cache hit. The report lists the replayed sequence
length and query length for each request.

For an authorized Video catalog, follow the
[OneRec catalog preparation steps](../../docs/user_guide/onerec_quickstart.md#2-build-the-v1-constraint-table-inputs).
Pass `--sid-catalog "$ONEREC_WORKDIR/video_constraint_triples.json"` to both
probes to select a deterministic subset of the catalog. Supply the same `--width`
to both probes for a different startup width, and use `--sid-catalog` for widths
above four. Full-catalog recommendation quality requires the labeled Video
evaluation data and the repository's
[OneRec quality benchmark](../../docs/benchmarking/README.md).

## Verify Qwen3 GR Beam lifecycle on MLU

Run the lifecycle probe with the same local Qwen3 snapshot and installed MLU
wheel. The default run uses fresh EngineCore processes for native failure
injection and verifies that the same frontend process can load the model again.

```bash
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1
PYTHONPATH="$MLU_TOOLS" python "$MLU_TOOLS/probe_gr_beam_lifecycle.py" --model "$QWEN3_MODEL"
```

Use `--case lifecycle` to check queued and active cancellation, stale Worker
receipts, and direct EngineCore rejection and recovery. Use `--case execute`
or `--case sample` to isolate one native failure and the subsequent offline
reconstruction. The report records Worker dispatches, retirement, child
process exit codes, and matching full and compact output paths after recovery.

Use `--case lifecycle --decode-graph` with the supported width-four graph
profile. It cancels an active request after the first Decode replay and
checks that the next request replays both Decode graphs. It also checks
replays and retirement after a stale receipt with a dispatched successor.
Add `--prefill-graph` to check cold and prefix-cached Prefill replay counts
through the same cancellation, rejection, and recovery sequence.

Use `--profile onerec --model "$ONEREC_MODEL" --paged-decode` for OneRec.
The probe checks the public SID markers and three effective steps, and
compares concurrent distinct prompts with their serial results. If the
offline and HTTP probes use a local SID catalog, pass the same
`--sid-catalog` to the OneRec lifecycle probe.

For eager OneRec widths 32 and 128, set `--width` and pass the wide probe's
`--sid-catalog`. The lifecycle probe injects both native failures in the first
Decode stage and verifies the original KV bindings after the forward fails.

## Profile the Qwen3 MLU graph modes

Keep the same installed wheel, model snapshot, fixture, MLU and cache mode
for the comparison. Record separate runs for `--cache cold` and `--cache warm`.

```bash
PYTHONPATH="$MLU_TOOLS" python "$MLU_TOOLS/profile_gr_beam.py" --model "$QWEN3_MODEL" \
  --cache warm --iterations 40
```

Run with `--decode-graph` for Decode-only replay. Add `--prefill-graph` to
measure both graphs. Capture is warmed before sampling. The JSON includes
the actual Prefill token count, graph replay counts, p50/p95/p99 latency,
sequential request rate and peak allocator usage. Collect stage timings in
a separate run with `--instrument-device`.

For a OneRec paged/split comparison, set `--profile onerec` with the OneRec
snapshot. Repeat each cache mode with and without `--paged-decode` on the
same device. The report includes the selected KV pool and its persistent
workspace size under `private_kv_bytes`.

Use `--width 32` or `--width 128` to measure wide eager Beam. For OneRec,
pass the same `--sid-catalog` as the precision probe. Compare runs with the
same catalog and prompt lengths. The report includes the number of catalog
paths to distinguish a full workload from an underfilled one.
Measure native replay and shared KV as separate runs on the same MLU. Add
`--paged-decode` for the shared KV run. Repeat for `--cache cold` and
`--cache warm`.

For placement and transfer analysis, add `--trace-output /path/to/trace.json`
to an instrumented run. The profiler captures one additional request after
the measured iterations. Open the Chrome trace to inspect CPU intervals
named `gr.mlu.*`, device kernels, copy direction and synchronization calls.
