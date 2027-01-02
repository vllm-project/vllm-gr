# Qwen Offline Beam Search V1 Benchmark

This directory contains a synthetic Beam runner, workload generator and shell
entry point for CUDA performance measurements. The examples use Qwen3-0.6B as
a benchmark fixture.

This benchmark runs the offline `GRLLM.beam_search` API directly from a
vllm-gr checkout. It does not depend on gr-inference or an API server.

## Quick start

```bash
MODEL=/path/to/Qwen3-0.6B \
TOKEN_ID_START=1000 TOKEN_ID_END=2000 WORKLOAD_SEED=0 \
CUDA_VISIBLE_DEVICES=0 \
CONTEXT_LEN=128 BEAM_WIDTH=128 BEAM_STEPS=3 \
REQUESTS=1 WARMUP_RUNS=1 REPEAT=5 \
benchmarks/qwen/run_beam_search_benchmark.sh
```

By default, the launcher creates or reuses `.venv` and installs this
checkout in editable mode if needed. Set `INSTALL_MODE=skip` to require an
existing environment that imports this checkout or `INSTALL_MODE=always`
to reinstall it.

Automatic workload generation reads the text vocabulary size from the local
`MODEL/config.json`. For Qwen3.5 Dense and MoE, both the generator and the
benchmark require an explicit positive integer `text_config.vocab_size`,
even if a top-level `vocab_size` is present. For Qwen3, both use the top-level
`vocab_size` when `text_config` is absent or `null`.
Set `WORKLOAD_JSONL` to reuse existing input IDs with either a local
checkpoint or a model ID.

`BEAM_STEPS=3` means three generated Beam stages: the Prefill produces the
first Beam result and two Decode stages produce the next two results.
`DECODE_STEPS` is accepted by the shell wrapper as a compatibility alias.

Results are written under `results/beam_search/`, which is ignored by git.
The result JSON includes per-run wall latency, request latency, QPS, generated
tokens/s, Beam candidates/s, output token IDs/scores, runtime versions, and
the exact vllm-gr commit.

## Timeline

Enable a gzip-compressed PyTorch CPU/CUDA timeline that can be opened directly
in Perfetto:

```bash
MODEL=/path/to/Qwen3-0.6B \
TOKEN_ID_START=1000 TOKEN_ID_END=2000 WORKLOAD_SEED=0 \
REPEAT=5 TIMELINE=1 \
benchmarks/qwen/run_beam_search_benchmark.sh
```

By default, `TIMELINE_REPEAT` follows `REPEAT`, so the trace above contains
five complete `beam_search` runs. The profile runs execute after ordinary
measurement and are excluded from the reported latency/QPS samples. Useful
optional settings are:

```bash
TIMELINE_REQUESTS=1
TIMELINE_REPEAT=5
TIMELINE_RECORD_SHAPES=1
TIMELINE_WITH_STACK=1
TIMELINE_WITH_MEMORY=1
TIMELINE_OUTPUT=/tmp/vllm-gr-beam-v1.json.gz
```

Shape, stack, and memory collection are disabled by default because they add
substantial trace volume and profiler overhead.

## Constraint table

This Qwen benchmark requires an enabled canonical CUDA constraint table.
For a real recommendation benchmark, pass a triples document produced by the
vllm-gr constraint tooling:

```bash
MODEL=/path/to/model \
TOKEN_ID_START=1000 TOKEN_ID_END=2000 \
CONSTRAINT_TRIPLES=/path/to/constraint_triples.json \
benchmarks/qwen/run_beam_search_benchmark.sh
```

When `CONSTRAINT_TRIPLES` is omitted, the benchmark creates a synthetic
three-level table to exercise the V1 Beam path. The
default `SYNTHETIC_TOKEN_LAYOUT=spread` selects tokens across the shared
`[TOKEN_ID_START, TOKEN_ID_END)` interval. The same bounds apply to input
IDs and output constraint tokens. The synthetic table needs at least
`3 * BEAM_WIDTH` distinct non-special tokenizer IDs in this interval; an
insufficient interval raises an error rather than selecting outside it. Synthetic constraints
are for performance/debugging only and are not a substitute for the business
SID catalog.

## Direct Python invocation

Generate a workload independently so it can be inspected and reused across
multiple benchmark invocations:

```bash
.venv/bin/python benchmarks/qwen/make_workload.py \
  --model-dir /path/to/Qwen3-0.6B \
  --context-len 128 \
  --requests 1 \
  --token-id-start 1000 --token-id-end 2000 --seed 0 \
  --output-jsonl results/beam_search/workload.jsonl
```

Then pass that exact JSONL file to the benchmark:

```bash
.venv/bin/python benchmarks/qwen/benchmark_v1.py \
  --model /path/to/Qwen3-0.6B \
  --output-json results/beam_search/manual.json \
  --workload-jsonl results/beam_search/workload.jsonl \
  --token-id-start 1000 --token-id-end 2000 \
  --context-len 128 \
  --beam-width 128 \
  --beam-steps 3 \
  --requests 1 \
  --warmup-runs 1 \
  --repeat 5
```

The generator reads `vocab_size` from the local model's `config.json` and
requires `0 <= token_id_start < token_id_end <= vocab_size`. The range is
half-open: start is included and end is excluded. Choose the interval for
the shared input/output vocabulary; `[1000, 2000)` above is an example, not a business SID
catalog. Each request samples exactly `context_len` IDs uniformly with
replacement using seed `seed + request_index`. A fixed seed and configuration
produce reproducible workloads; increasing the request count preserves the
existing rows. Length does not have to be a multiple of the interval size.

This ID-based mode does not encode/decode text and does not load a tokenizer.
All IDs must come from the supplied interval; the generator cannot determine
whether that interval represents valid business SID sequences. The constraint
table defines legal output paths within that interval. Provided real triples
are compiled and checked against the same bounds before the engine starts;
out-of-range tokens cause an error, not silent filtering.

Set `WORKLOAD_JSONL=/path/to/existing.jsonl` in the shell wrapper to skip
generation and reuse exactly the same input file, including an externally
tokenized workload. `TOKEN_ID_START` and `TOKEN_ID_END` are always required,
including for reused workloads, whose input IDs are checked against them;
`WORKLOAD_SEED` defaults to zero. The direct benchmark also requires
`--workload-jsonl`. No workload is silently regenerated by the Python benchmark.
Constraint triples and the canonical artifact default beside the result JSON.

Run the shell entry point with `--help`, or the Python entry point with
`--help`, for all supported settings.

## Reading the result JSON

`input_token_lengths` lists the lengths of the token ID arrays actually sent,
in request order. `context_len` reports their common length, or `null` for
mixed lengths. `declared_context_len` records the CLI setting.

`input_fingerprint` is the SHA-256 hex digest of the consumed prompts in
request order. Each prompt contributes its compact JSON array of token IDs
followed by a newline (LF). File paths, request metadata and unused rows
do not affect the digest. Compare constraint and tokenizer digests separately.

Each measured round records the original request latencies and interpolates
p50, p95 and p99 linearly across its sorted samples. The top-level percentile
medians are medians across measured rounds. Warmup and profiler runs are
excluded.

## Qwen3.5 Beam correctness reference

Use a local Qwen3.5-0.8B safetensors snapshot with its tokenizer and a
Transformers version that supports Qwen3.5. From the repository root, run
the following command with a new output path.

```bash
python -m benchmarks.qwen.beam_reference \
  --model-dir /path/to/Qwen3.5-0.8B --device cpu \
  --prompt-ids 4 5 --beam-width 2 --steps 3 --output reference.json
```

The reference runs a separate Transformers forward pass on the full prompt
and each surviving suffix with caching disabled. It feeds the resulting
candidates to the NumPy Beam selector. This checks small fixed-width cases
independently of the GR scheduler, shared state and CUDA kernels. It does
not enable hybrid models in the GR engine or measure serving latency.

By default all vocabulary tokens are eligible. For a three-step SID search,
add `--table /path/to/table.safetensors` using a single-Trie
`constraint_table_v1` artifact built with the same tokenizer. When comparing
to a sliced LM head, also pass `--slice-head`. This limits the log-softmax
denominator to the continuous window spanning all three levels, including
ineligible tokens inside that window. The model still computes full logits.
The reference computes log-softmax in FP64 so that small probabilities
across a large vocabulary contribute to each parent's denominator. It rounds
selected log probabilities to FP32 before accumulating beam scores in FP32.

For strict path comparisons, choose inputs with clear gaps between logits
at each parent's Top-K cutoff and between cumulative scores at the global
beam cutoff and in the final ranking.

At the first divergence, check for an exact tie at the per-parent cutoff.
With equal logits for legal IDs `[1, 3]` and width 1, the reference and the
CUDA constrained Top-K kernel keep ID 1 because it comes first in the table.
A backend without deterministic tie-breaking may keep ID 3 at the same
score, changing all later prefixes.

Even when both implementations select the same token IDs for each parent,
rounding differences between CUDA's FP32 logsumexp and the reference's
FP64 log-softmax can reverse close rankings across parents. Before
investigating recurrent state or the KV cache, compare the gap in
`cumulative_logprob` with the scoring differences between implementations.

- If only the final order differs, compare the paths that swapped ranks.
- If different paths survive at beam width `W`, compare ranks `W` and
  `W + 1` before pruning. The trace only records survivors, so you may
  need to recompute the discarded path's score.

The output records input IDs, file digests, model dtype and search settings.
Each list in `trace` contains only live paths, with zero-based `parent` indices
into the previous list (the prompt is row zero initially). Compare intermediate
rows in parent-grouped execution order and final rows in score order. Check
each token path, incremental `logprob` and FP32 `cumulative_logprob`. The
per-parent candidate count equals the beam width. Temperature and length
penalty are one, and EOS does not end a path early.
