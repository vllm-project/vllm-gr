# Examples

## Run OneRec offline

Install the [CUDA runtime](../docs/getting_started/installation/gpu.md) or
[Ascend runtime](../docs/getting_started/installation/npu.md). Run these commands from the
repository root in Bash. The first run needs only a local OneRec-1.7B model
snapshot with its tokenizer.

If you already have the snapshot, set `ONEREC_MODEL` to its directory.

```bash
export ONEREC_MODEL=/absolute/path/to/OneRec-1.7B
```

To download the snapshot with the Hugging Face CLI, use a directory outside
the checkout.

```bash
export ONEREC_MODEL="$HOME/.cache/vllm-gr/models/OneRec-1.7B"
hf download OpenOneRec/OneRec-1.7B --local-dir "$ONEREC_MODEL"
```

### CUDA

```bash
python examples/offline_inference/beam_search/quickstart.py --model "$ONEREC_MODEL"
```

### Ascend

```bash
export VLLM_PLUGINS=vllm_gr,vllm_gr_ascend
python examples/offline_inference/beam_search/quickstart.py \
  --model "$ONEREC_MODEL" --constraint-backend npu --execution eager
```

### Expected output

With the defaults, `request=0 returned_beams=128` means the first request
returned 128 candidates. The script shows the five highest-ranked candidates
with their `beam_tokens` and `cumulative_logprob`. It uses
`Recommend the next video.` by default. Pass `--prompt /path/to/prompt.txt`
to use a UTF-8 file at its natural token length.

Full-vocabulary search can return candidates outside your catalog.
[Try a small catalog](offline_inference/beam_search/README.md#run-with-a-constraint-table)
to restrict the output to known items.

## Sample OneRec SIDs with replacement on CUDA

Build a [single-Trie constraint table](../docs/configuration/constraint_tables.md#single-trie)
with the model's tokenizer and set `ONEREC_TABLE` to the resulting file.
Run the [offline example](offline_inference/iid_sampling.py) with ModelRunner V2
in eager mode.

```bash
python examples/offline_inference/iid_sampling.py \
  --model "$ONEREC_MODEL" --table "$ONEREC_TABLE" --num-samples 128
```

`GRLLM.sample_sids` takes a tokenized history without the next SID begin marker.
It returns three-token SIDs with their counts and the number of distinct prefixes
at each step. Draws that share a prefix use one model row and sample independently
from that row. The example reads the checkpoint's sampling settings. For
OneRec-1.7B these are temperature 0.6, top-k 20 and top-p 0.95.

Use `sample_sids_batch` for a configured batch size of up to eight histories.
Optional `trie_ids` and results follow input order. A seed applies to the whole
batch. Histories keep separate distributions, and attention pads each stage
to the largest number of live prefixes across histories.

## Run OneRec over HTTP

Use the same local model and apply the
[CLI dispatch patch](../docs/cli/README.md#enable-gr-dispatch). On Linux
with Bash and curl 7.76 or later, run:

```bash
python examples/online_serving/beam_search/quickstart.py --model "$ONEREC_MODEL"
```

On Ascend, append `--constraint-backend npu`. The command starts a local
server, sends one prompt, prints the returned SIDs, verifies them against the
two-entry sample catalog, and stops the server. If both SIDs are returned, the
last verification line reads `SUCCESS: All 2 generated SIDs exist in the catalog.`

Both quickstarts accept `--prompt FILE` for a natural-length UTF-8 prompt
and `--catalog FILE` for constraint triples. The offline default searches the
full vocabulary. The HTTP default searches the sample catalog. To compare
the two, supply the same model, prompt and triples to both. See the
[HTTP guide](online_serving/beam_search/README.md) for custom inputs and
instructions for keeping a server running.

## Run gRPC

- [Check the CUDA gRPC installation](online_serving/grpc/README.md#check-the-grpc-installation)
  with two RPCs against a locally generated test checkpoint.
- [Serve a real OneRec model over gRPC](online_serving/grpc/README.md#serve-onerec-over-grpc)
  with the same catalog and server configuration as HTTP.

## Run Sidecar hot updates

Follow the [Sidecar example](sidecar/README.md) to configure checkpoint and
Trie updates for running gRPC instances and check the version on each instance.

## ModelRunner

The CUDA examples use ModelRunner V2 with vLLM 0.36.0. See the
[configuration guide](../docs/configuration/README.md#modelrunner-selection)
and [Prefill capture guide](../docs/design/feature/cuda_prefill_graph.md#configuration).
The [Ascend guide](../docs/getting_started/installation/npu.md) covers the
native GR plugin and its single-rank ModelRunner V2.

## Measure performance

- [Measure offline Beam Search latency](offline_inference/beam_search/README.md#measure-latency-without-profiling)
- [Measure offline or online throughput](../docs/benchmarking/throughput.md)

### Profile shared-prefix IID sampling

Prepare the [RecIF dataset and full CUDA catalog](../docs/benchmarking/README.md#prepare-the-catalog)
using the OneRec snapshot in the [Video baseline](../tests/baseline/beam_v1_recall.json).
Run the [IID profiler](../benchmarks/open_one_rec/profile_iid_sampling.py) from
the repository root.

```bash
python -m benchmarks.open_one_rec.profile_iid_sampling \
  --model "$ONEREC_MODEL" --dataset-path "$ONEREC_DATA/benchmark_data" \
  --table "$ONEREC_WORKDIR/constraint_table.safetensors" \
  --batch-size 8 --cache hot --output iid-profile.json
```

The profiler verifies the Video prompts and catalog, then replays the first
24 histories with fixed seeds. It compares shared and unmerged IID draws in
one eager CUDA engine. `--cache hot` enables prefix caching and warms the
prompts. `--cache cold` disables prefix caching. `post_prefill_ms` measures
from synchronized Prefill completion through sampling, both Decode forwards
and delivery of the SID counts. `request_ms` includes the diagnostic
synchronization.

For end-to-end offline throughput, run the same command with a fresh stream
of paired seeds. Use a fresh Triton cache directory for each run to include
first encounters with new widths. This mode leaves the stage runner untouched.

```bash
VLLM_ENABLE_V1_MULTIPROCESSING=1 TRITON_CACHE_DIR="$(mktemp -d)" \
python -m benchmarks.open_one_rec.profile_iid_sampling \
  --model "$ONEREC_MODEL" --dataset-path "$ONEREC_DATA/benchmark_data" \
  --table "$ONEREC_WORKDIR/constraint_table.safetensors" \
  --batch-size 8 --cache hot --kv-gib 8 --mode throughput --num-seeds 240 \
  --output iid-throughput.json
```

Both modes use 128 draws per history and the checkpoint's temperature,
top-k and top-p. Only the unmerged control bypasses grouping before each
Decode forward. The terminal step and result transport are identical.

Throughput mode warms both arms on the same 24 histories, then pairs the
same batches and seeds (10000 through 10239 by default) across arms.
Each block runs four windows of 12 back-to-back calls in unmerged, shared,
shared, unmerged order. Set `--num-seeds` to a positive multiple of 24.
Histories per second divides the total histories by the total window time
for each arm. This includes Prefill, newly encountered widths and delivery
of SID counts. Arm switches, cache counter reads and catalog checks run
outside the timed windows. The JSON records each window's inputs, timings
and count digest. `widths_from_bags` estimates the two Decode widths from
the largest distinct prefix count in each batch for shared IID and the
draw count for the control. A null `verified_cache_hits` means the counters could
not be matched to the window's input tokens.
