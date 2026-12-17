# Diagnostic: vllm-gr#1136 startup loop

Temporary tooling for
[vllm-gr#1136](https://github.com/vllm-project/vllm-gr/issues/1136): an
intermittent `CUDA error: an illegal memory access was encountered`, raised by
the first `torch.cuda.synchronize()` of the Prefill FULL graph capture in the
real (second) capture pass while the Decode benchmark starts its engine on L4.

It is not product code. Nothing under `vllm_gr/` imports it.

## What one attempt does

An attempt starts the same benchmark process as the `sid2pid` group of
`tests/e2e/beam_recall_gate.py`, with the gate's arguments and environment, and
leaves it right after `GRLLM` finished startup. `plain` is therefore the
production path up to the first inference call.

| Mode | Added to `plain` |
| --- | --- |
| `plain` | Nothing. |
| `trace` | Host-side timestamps and free memory around every Prefill FULL capture step. |
| `layersync` | `trace`, plus a device synchronize after every eager Prefill attention call. |
| `blocking` | `CUDA_LAUNCH_BLOCKING=1`, so a fault is reported at the launching call. |

All lines the tools write start with `DIAG1136`. The job log holds an
`ATTEMPT_BEGIN` line, the interesting lines of the attempt, an `ATTEMPT` line
with a JSON record, and the last 160 lines of every attempt that did not pass.
The `diag1136/` artifact directory additionally holds the complete
`attempts/<tag>/run.log`, `failure.json` and `memory_snapshot.pickle` of failed
attempts, `environment.txt` and `summary.json`.

Reading the record of a failing attempt:

| Field | Meaning |
| --- | --- |
| `full_step_to_traceback_s` | Seconds from the real pass's largest Prefill FULL step to the reported fault. The four CI failures of the issue measured 1.02 to 1.23 s; a passing step takes about 1.4 s. |
| `warmup_host_launch_s` | Host time spent launching the eager warmup forward. |
| `sync_begin_to_fail_s` | Time the capture's own synchronize waited before the fault. `trace` and `layersync` only. |
| `last_layer_sync_fail` | The attention call whose synchronize reported the fault. `layersync` only. |
| `layer_sync_ok` | Attention calls that synchronized cleanly before it. |

`cold: true` marks attempts that started without the compile caches a fresh CI
pod does not have; see `--cold-first` below.

## Run

The diagnostic branch replaces the CUDA Ready pipeline with one L4 step, so a
`ready`-labelled pull request runs only this loop. To run it by hand on a CUDA
host that has the gated model and dataset, from the repository root with the
same variables the Decode benchmark step sets:

```bash
VLLM_GR_TARGET_DEVICE=cuda \
V1_RECALL_GPU_MEMORY_UTILIZATION=0.7 \
V1_RECALL_PREFILL_TOKEN_BUCKETS="12288 16384 22808" \
python3 tools/diag/issue1136/run_startup_loop.py --modes plain,layersync,blocking
```

`--cold-first N` deletes the compile caches below `$HOME` and the temp
directory before each of the first N attempts. Leave it at the default `0`
unless the run should mimic a fresh pod.
