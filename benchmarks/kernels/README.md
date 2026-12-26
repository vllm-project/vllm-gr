# Kernel tuning

`tune_beam_topk.py` tunes the launch parameters of the hierarchical CUDA Beam
Top-K and writes tables in the format described in
[Tuned Beam Top-K launch configs](../../docs/configuration/gpu_tuning.md#tuned-beam-top-k-launch-configs).

```bash
python benchmarks/kernels/tune_beam_topk.py --out results
```

For each shape and kernel batch size, the tuner times the default config and
sweeps the tile size, the local and merge warp counts and the merge fan-in.
It keeps a candidate only if its winners are bit-identical to the default and
it is faster by `--margin` in an interleaved re-measurement. Every candidate
runs through the production function with an explicit config.

| Option | Meaning |
| --- | --- |
| `--shapes` | Comma list of `WxK` or `WxKxS`; S defaults to W. |
| `--batches` | Requests per Decode step, default `1,2,4,8`. |
| `--mode` | `per-request` tunes kernel batch 1, `batched` tunes each B, `both` (default) tunes both. |
| `--timing` | `eager` (default) or `graph` for CUDA graph replay. The table records it. |
| `--baseline-only` | Time the default config without a sweep. |
| `--quick` | Sweep warp counts 4 and 8 only. |

The output directory contains:

- `tuned_configs/beam_topk/*.json`, one table per shape for this device.
- `summary.md`, the Top-K time of one Decode step for B requests: one call per
  request (`per-request`) and one call for all requests (`batched`), each with
  the default and tuned configs.
- `candidates.csv`, every candidate with its status, timings and scratch size.
- `env.json`, the runtime, device and revision.

To try the tables before adding them to `vllm_gr/ops/cuda/tuned_configs/`,
point `VLLM_GR_TUNED_CONFIG_DIR` at `results/tuned_configs`. Tables apply only
to the device name in their filename. Re-tune after Triton or kernel changes;
the tables record the Triton version.

To check the harness against the torch reference without a GPU, run it under
the Triton interpreter:

```bash
TRITON_INTERPRET=1 python benchmarks/kernels/tune_beam_topk.py --self-test
```
