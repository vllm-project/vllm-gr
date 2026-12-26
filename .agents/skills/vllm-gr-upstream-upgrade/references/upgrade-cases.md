# Worked vLLM upgrade cases

Choose the risks the current change introduces. The examples draw on
[the 0.34 migration](https://github.com/vllm-project/vllm-gr/pull/1044)
and [the 0.36 release candidate](https://github.com/vllm-project/vllm-gr/pull/1220).
Use the code and tests from the revision under review. The examples need
no historical PR checkout.

## Runtime compatibility across providers

Suppose only the CUDA requirement moves to a new vLLM release. Set `base`
and `head` to the full commit IDs of the PR target and proposed tip. From
the repository root, inspect the declarations changed by the branch.

```bash
git diff "$base...$head" -- requirements/ setup.py pyproject.toml \
  vllm_gr/platforms/compat.py docker/ascend/runtime-constraints.txt
```

Compare the resulting pins with the [resolver](../../../../tools/ci/resolve_runtime.py).
In the [resolver tests](../../../../tests/ci/test_ci_runtime.py),
`test_partial_pin_updates_fail` changes one declaration at a time. Each
mismatch must fail before installation. Also check the installed wheel
and the version reported by a real worker.

Trace which providers consume each pin. In the 0.36.0rc0 upgrade, ROCm
followed the shared vLLM pin. Native Ascend used the empty-device build
with Torch 2.14.0+cpu and torch-npu 2.14.0. The external Ascend provider
still used vLLM 0.34.0 and vLLM-Ascend 0.34.0rc1. Check which providers
still exist in the target tree before carrying forward any pairing.

## Retiring upstream patches

Suppose upstream now stages arrays directly. Compare the active and retired
entries in the [inventory](../../../../docs/design/patch_inventory.yaml).
For GR-PATCH-011, follow `test_worker_prefill_input_owns_native_token_snapshot`
in the [token tests](../../../../tests/v1/beam/test_numpy_tokens.py).
After scheduling prompt `[1, 2, 3]` and token 4, overwrite the first source
token and append token 5. The worker must still see prompt `[1, 2, 3]`
and Prefill tokens `[1, 2, 3, 4]`. This checks ownership after buffer reuse.

For GR-PATCH-003, the [packed logprobs test](../../../../tests/patch/test_patch_initialization.py)
makes the old `append_fast` path fail if called. Verify that native
`append_rows` preserves results before retiring the hook. For a hook
that remains necessary, test its limits. GR-PATCH-026 applies only during
native Ascend model construction in `VLLM_COMPILE` mode with the Ascend
compiler. The [compilation tests](../../../../tests/ascend/test_compilation.py)
check that a failed load also restores the original constructor.

## Worker startup and IPC

Suppose a new runner factory starts successfully but its slotted output
loses GR receipts across processes. On CUDA, start with
`test_engine_entrypoint_startup[offline-16]` in the
[entrypoint suite](../../../../tests/e2e/test_engine_entrypoint_startup_gpu.py).
Check the [driver assertions](../../../../tests/helpers/entrypoint_drivers.py)
for the loaded runner, version and ordinary generation.

Then trace the [worker output](../../../../vllm_gr/v1/worker/outputs.py)
through `test_spawned_worker_round_trips_dispatch_and_retirement` in the
[scheduler suite](../../../../tests/v1/engine/test_async_scheduling_scheduler.py).
The stage result alone must leave the session pending. Check that stage,
batch and retirement receipts survive transport and the scheduler publishes
the terminal result after release. If request types changed, check the
[wire tests](../../../../tests/contract/test_engine_core_protocol_contracts.py)
for collisions between native pause and GR submission.

## Beam ranking and compiler precision

Suppose aggregate Recall looks stable after changing compiler defaults.
Compare Top-K sets, order and scores on the same tokenized inputs.
In a [paired H20 experiment](https://github.com/vllm-project/vllm-gr/pull/1220#discussion_r4977514077),
the 0.36.0rc0 defaults changed the Top-32 set on 115,202 of 130,259 inputs
relative to 0.34. Keeping native RoPE and disabling IR wrapping restored
all 128 ordered candidates and recorded scores for that BF16 OneRec workload.

Keep this setting in the [OneRec deployment](../../../../docs/configuration/README.md#onerec-on-cuda).
Try a report with wrapping disabled in the requested config but enabled
or missing in the effective settings. The [Recall comparator tests](../../../../tests/benchmarks/beam_search/test_compare_recall_baseline.py)
require rejection in both cases.

## Graph replay and shape changes

Suppose warmup captured the expected shapes. For two full CUDA batches of
four followed by a short tail, include the tail in Recall. Check only the
two full batches for the B4 replay claim. The [replay cases](../../vllm-gr-pr-review/references/review-cases.md#cuda-and-ascend-replay)
show how a missing worker replay or an extra fallback invalidates the claim.

On Ascend, exercise batches of 2, 1 and 2 in
`test_onerec_npu_graph_shape_switch` in the [public API suite](../../../../tests/e2e/test_onerec_public_api_npu.py).
Compare each batch with its own eager reference. For three steps, expect
two FULL Decode dispatches per batch and no increase in fallbacks.
In the [warmup regression](../../../../tests/e2e/test_run_offline_benchmark_npu.py),
a TND replay count of two before and after two measured calls means zero
measured replays.

## Benchmark comparability and calibration

Suppose latency improved but the new driver stopped timing output
materialization. The [A/B tests](../../../../tests/benchmarks/beam_search/test_beam_v1_performance_ab.py)
reject even identical samples when the paired driver digests or timing
protocols differ. Repeat both sides with one driver and matching boundaries.
Follow the [benchmark skill](../../vllm-gr-benchmark/SKILL.md) for calibration.

The [Ascend fixture](../../../../tests/benchmarks/beam_search/test_performance_npu.py)
provides a reviewed 910B4 profile for a 910B3 run. Expect a candidate
profile and no comparison. Report the missing device baseline separately
from a measured regression.

## Reusing evidence after a revision change

Set `tested` to the full commit ID the job actually checked out, including
a synthetic merge when applicable. Set `head` to the proposed tip. Compare
the snapshots directly. A merge-base diff can hide changes present only
in the tested tree.

```bash
git diff --name-status "$tested" "$head"
git rev-parse "${tested}^{tree}" "${head}^{tree}"
```

- If only guidance changed, recheck those documents. Before reusing runtime
  results, check the image, installed packages, inputs and effective settings
  even when the tree IDs match.
- If Ascend QKV fusion changed after testing, revisit the [fusion suite](../../../../tests/ascend/test_qkv_fusion.py).
  `test_qkv_pattern_matches_observed_npugraph_ex_chain` uses FakeTensor
  with torch-npu schemas. Pair it with `test_fused_qkv_one_rec_geometry`
  for device numerics. Confirm fusion in the executed graph or trace
  before claiming the compiled model took that path.

If the job used local edits, include the patch and any untracked inputs.
If the tested snapshot is unavailable, record the gap in the
[Test Result](../../vllm-gr-test/references/test-result.md) and identify
which checks need repeating.
