# Offline Beam Search benchmark

`benchmark.py` is the example-level quick check for the checkout under test. It
measures Beam Search batch latency without starting a profiler, requires
`--repeat`, and does not accept profiler options. For profiler traces, use
`offline_beam_search.py --profile-dir`; for thinking or CoT timing, use
`thinking.py --repeat` or `cot.py --repeat`; those scripts keep their own
mode-specific flags.

## Scope and ownership

This script owns the repeated batch loop, latency percentiles, and benchmark
report. It reuses prompt isolation and the Beam primitive from `_beam_common.py`
and `_beam_runner.py`. It accepts Beam shape and execution controls such as
`--input-len`, `--execution eager|graph` (default `graph`),
`--dynamic-beam-widths`, and `--no-prefill-graph`, but not `--cot`,
`--enable-thinking`, thinking sampling
controls (`--max-tokens`, `--temperature`, `--top-p`, `--top-k`, `--seed`), or
profiler controls (`--profile-dir`, `--profile-warmup-runs`, `--profile-runs`).
Use `thinking.py`, `cot.py`, or `offline_beam_search.py --profile-dir` for those
modes. It is not a second workload benchmark: it does not prepare a dataset,
calibrate a baseline, or compare revisions. For official OneRec/Beam measurements, use
`vllm bench beam-performance offline --gr`, `vllm bench beam-performance-ab --gr`,
or the [offline A/B benchmark](../../../tools/AB_Tests/README.md). Keep dataset
preparation, A/B logic, and shared latency statistics under `benchmarks/`; do
not duplicate them here.

```bash
python examples/offline_inference/beam_search/benchmark.py \
  --model "$ONEREC_MODEL" \
  --repeat 5 \
  --output-json /absolute/path/to/beam_benchmark.json
```

Use `--catalog` for constrained batches and `--warmup-runs` to set the number
of untimed batches. See
[Measure latency without profiling](README.md#measure-latency-without-profiling).
For paired cold/warm A/B measurements against the OneRec dataset, use the
[offline A/B benchmark](../../../tools/AB_Tests/README.md) instead.
