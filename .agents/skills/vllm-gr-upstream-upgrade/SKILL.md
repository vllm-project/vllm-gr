---
name: vllm-gr-upstream-upgrade
description: Plan, implement or validate a vLLM upgrade or a change to its paired runtime dependencies in vLLM-GR. Use for provider compatibility, patch migration, CUDA and Ascend qualification, and rollback.
---

# Upgrade the vLLM runtime

Start with the requested release and the providers that must move together.
For a plan, return the migration decisions and proposed checks. Use the
[worked cases](references/upgrade-cases.md) to rehearse the risks that
apply to the change. For an implementation, follow the affected paths below.

## Establish the baseline

- Make one row per provider with the current and target vLLM build, Torch,
  device libraries, driver, wheel and image. Include providers staying on
  older versions. Separate observed combinations from supported ranges.
  Compare [runtime checks](../../../vllm_gr/platforms/compat.py),
  [requirements](../../../requirements/), [wheel metadata](../../../setup.py)
  and the [CI resolver](../../../tools/ci/resolve_runtime.py). Resolve native
  Ascend inside the prepared runtime because resolution checks installed
  packages there. Use the [resolver tests](../../../tests/ci/test_ci_runtime.py)
  to catch partial pin updates on a host.
- Save the known-good artifacts and deployment settings before replacing
  them. Freeze model and tokenizer revisions, ordered input fingerprints,
  constraints, widths, device and timing protocol. Record the actual runner
  and settings after startup. Retain per-input ranked tokens and scores
  alongside task metrics, replay counters and raw timings.

## Decide what to change

Trace each changed upstream interface to its GR caller. Check signatures,
call order, state ownership and failure paths against the target source.
Use the [development map](../../../docs/contributing/development.md) to
locate the owning implementation.

| If the upgrade changes | Decision and evidence |
| --- | --- |
| A patched upstream function | For each affected ID, retire, port or retain the hook. Check the native replacement or the remaining gap. Update the [inventory](../../../docs/design/patch_inventory.yaml), [patch guide](../../../docs/design/runtime_patch_inventory.md) and [contract tests](../../../tests/contract/test_upstream_patch_contracts.py) together. |
| Worker or runner construction | Trace allocation, profiling, capture and release of KV, workspace and graph buffers. Check [private API contracts](../../../tests/contract/test_upstream_api_contract.py) and start a real worker. Keep device choices in the [platform](../../../docs/design/module/platform_backend.md) and model capabilities in [models](../../../vllm_gr/models/). |
| Request types or slotted outputs | Compare [wire values and startup handshake](../../../tests/contract/test_engine_core_protocol_contracts.py). Serialize before first property access. Verify stage, batch and retirement receipts through a spawned worker. Exercise pause, resume and failure cleanup. |
| Request defaults or validation | Follow the effective parameters through affected offline, HTTP and gRPC paths. Distinguish zero from omission. Try an invalid later row and verify the batch leaves no partial state. |

Keep pins, installation and CLI hooks, image, runtime checks and the
corresponding worker deployable and reversible together. Update the affected
installation and deployment guides. Follow [packaging validation](../../../docs/contributing/dependency_policy.md#packaging-validation)
in a clean environment. Verify the imported wheel outside the checkout,
including the [Ascend worker process](../../../tests/ascend/test_installed_gr_runtime.py)
when applicable.

## Qualify each changed provider

1. Use the [test skill](../vllm-gr-test/SKILL.md) to select affected
   regressions and verify CI collection. Check the [runtime boundaries](../../../tests/platforms/test_runtime_boundaries.py)
   for shared changes. Collect native Ascend separately from the main suite.
2. Exercise ordinary and Beam requests, eager and compiled paths as
   supported. Switch batch sizes and include a supported shape outside the
   capture grid. Measure Prefill and Decode replay and fallback deltas around
   the requests. For sizing changes, check cold startup, saved plan reuse,
   invalidation, graph memory and first request.
3. Compare Top-K membership, order and scores per input before aggregate
   Recall. Locate the first divergent stage. Vary one compiler or operator
   setting at a time, rebuild affected caches and verify the effective
   setting in the serving process. Limit a workaround to the configuration
   that needs it.
4. Use the [benchmark skill](../vllm-gr-benchmark/SKILL.md) for paired runs.
   Match the driver within a pair, warmup, repetitions, synchronization and
   output consumption. Recalibrate if the timing boundary changes. Apply
   the [acceptance policy](../../../docs/contributing/ci/benchmark_acceptance.md)
   to matching hardware. Distinguish a measured regression, failed run and
   missing baseline. Keep candidate profiles separate from reviewed floors.

## Hand off the evidence and rollback plan

Use the [Test Result template](../vllm-gr-test/references/test-result.md)
per provider. Distinguish full runs, targeted reruns and the final head.
After integration or a history rewrite, compare the tested and proposed
trees. Recheck affected paths and external inputs such as rebuilt images.
Record uncovered hardware and exact follow-up commands. Use the
[author precheck](../vllm-gr-precheck/SKILL.md) when preparing a PR.

Specify who can roll back, the trigger and the known-good artifacts.
Restore the matching runtime, GR wheel, patches and deployment settings,
invalidate affected caches, then repeat startup and a fixed reference
request. Flag any untested rollback step.
