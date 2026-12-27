# Diagnostic: vllm-gr#1136 startup loop

Temporary tooling for
[vllm-gr#1136](https://github.com/vllm-project/vllm-gr/issues/1136): an
intermittent `CUDA error: an illegal memory access was encountered`, raised by
the first `torch.cuda.synchronize()` of the Prefill FULL graph capture in the
real (second) capture pass while the Decode benchmark starts its engine on L4.

This branch is for diagnostics only. Nothing under `vllm_gr/` imports it.

## Fixed and extensible KV comparison

Only PR #1213 routes Ready to [the L4 comparison](../../../.buildkite/diag-1136.yml).
Each of four workers runs eight fresh processes. A pair uses the same GPU,
OneRec revision, sid2pid inputs, batch size 4, beam width 128, memory budget
and buckets. Even workers start with fixed KV, odd workers with extensible
KV. Each worker reverses the order on every new pair. Compile caches are
isolated per process. The comparison uses plain mode throughout.

Both arms set `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1`. The diagnostic
launcher passes `enable_extensible_kv_cache` to the benchmark's GRLLM and
logs what the worker resolved before each Prefill capture. Successful
startup requires the following log evidence for 22,808 tokens and four
requests, in addition to reaching the first inference call.

| Requested KV | Evidence |
| --- | --- |
| Fixed | Two matching FULL starts with graph profiling and KV allocation in between, then actual capture completion. |
| Extensible | One matching FULL start, actual capture completion and KV expansion after warmup. |

Read `diag1136/shard-*/summary.json` by KV mode. `target_ima` identifies an
illegal access reported at the target shape and synchronization point.
Inspect the corresponding traceback. An error elsewhere still fails the
job. Missing coverage is `UNVERIFIED`. The loop continues after an illegal
access to collect the other arm, then fails on any error or incomplete run.
This experiment stops before Recall evaluation and does not measure replay.

Run one worker locally on an assigned L4 with a new output directory.

```bash
V1_RECALL_GPU_MEMORY_UTILIZATION=0.7 \
V1_RECALL_PREFILL_TOKEN_BUCKETS="12288 16384 22808" \
python3 tools/diag/issue1136/run_startup_loop.py \
  --compare-kv --attempts 8 --output-dir "$(mktemp -d)"
```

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
| `full_step_to_traceback_s` | Seconds from the largest serving Prefill FULL step to the reported fault. |
| `warmup_host_launch_s` | Host time spent launching the eager warmup forward. |
| `sync_begin_to_fail_s` | Time the capture's own synchronize waited before the fault. `trace` and `layersync` only. |
| `last_layer_sync_fail` | The attention call whose synchronize reported the fault. `layersync` only. |
| `layer_sync_ok` | Attention calls that synchronized cleanly before it. |

`cold: true` marks attempts that started without the compile caches a fresh CI
pod does not have; see `--cold-first` below.

## Compute Sanitizer attempts

`--sanitizer-attempts N` runs `N` attempts right after the first one under
`compute-sanitizer`, in `plain` mode and one tool per attempt: `memcheck`,
then `initcheck`. They are slower than the others and have their own timeout
(`--sanitizer-timeout-minutes`).

| Tool | Reports | Answers |
| --- | --- | --- |
| `memcheck` | Every out-of-bounds or misaligned access, whether or not it happens to hit an unmapped page. | Which kernel reads or writes outside its allocation, in a run that passes. |
| `initcheck` | Reads of memory nothing has written since the driver allocated it. | Whether an index or length comes from uninitialized memory. |

The tool writes `attempts/<tag>/sanitizer-<tool>.<pid>.log`; the `ATTEMPT`
record carries a `sanitizer` object with the error count, the error kinds and
the kernels, and the job log repeats it on a `SANITIZER` line. An attempt whose
startup completed but whose log holds errors is `SANITIZER`, not `OK`.

`--sanitizer` names the binary. By default it is looked up on `PATH` and under
`/usr/local/cuda*`; when it is missing, or when it fails to start the
benchmark, the remaining attempts run without it.

## Run

For a separate instrumented run, use a fresh directory and the same inputs.

```bash
VLLM_GR_TARGET_DEVICE=cuda \
V1_RECALL_GPU_MEMORY_UTILIZATION=0.7 \
V1_RECALL_PREFILL_TOKEN_BUCKETS="12288 16384 22808" \
python3 tools/diag/issue1136/run_startup_loop.py --modes plain,layersync,blocking
```

`--cold-first N` gives the first N unsanitized attempts private compile
caches. The default is zero outside the paired comparison. Existing
attempt directories are rejected to avoid mixing sanitizer logs.
