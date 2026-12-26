# Native Ascend backend

The [GR platform](../gr/platform.py) supplies a stage adapter when the worker
constructs the native `AscendModelRunner`. The adapter and the worker share
one runner and one `AscendBeamExecution` per model. Keep imports one-way.
`gr/` can import `backend/`. All modules in `backend/` must load without
`vllm_gr.platforms.npu.gr`, including code reached through local imports.
Both layers can use the shared Beam, constraint and worker contracts.

- [GR stage handling](../gr/runner.py) pairs execution with sampling and
  retirement. After model loading, [GR configuration](../gr/config.py)
  checks whether the loaded model supports the stage LM head. The runner
  uses the resolved options to prepare projections, workspaces and graphs.
- [Beam execution](beam/runner.py) owns the session, suffix KV and constraint
  version. It passes stage outcomes to [GR output handling](../gr/output.py)
  for receipts and terminal formatting.
- [Async output](worker/async_output.py) owns the transfer until the copy
  event completes. A failed wait preserves the session and buffers. After
  a successful wait, even a formatting error releases ownership exactly once.

## Upstream contracts and local changes

Check the revisions in the [NPU image](../../../../docker/Dockerfile.npu.ci)
and the [runtime version checks](../../compat.py) together on upgrades.
The current image builds vLLM `v0.36.0rc0` (`86057816`) with the empty target
and xLLM operators from `6bda7623`.

| Upstream source or interface | Local adaptation |
| --- | --- |
| vLLM `platforms/interface.py` and `v1/worker/worker_base.py` | [Platform](platform.py) selects the native worker and maps the previous worker path. [Worker](worker/worker.py) initializes one Ascend rank and owns device teardown. |
| vLLM `v1/core/sched/output.py` and `v1/outputs.py` | [Model runner](worker/model_runner.py) builds native empty outputs. Async Beam completion implements `AsyncModelRunnerOutput`. |
| vLLM `v1/attention/backend.py` and `v1/kv_cache_interface.py` | [Attention](attention/backend.py) handles paged Prefill KV. [Graph management](graph/manager.py) keeps capture and replay buffers alive. |
| xLLM operator schemas | [Operator loading](ops/xllm/loader.py), [XAttention](ops/xllm/xattention.py) and [Beam selection](ops/xllm/beam.py) adapt Decode inputs and reorder suffix KV. |

## Upgrade checks

From the repository root, check import isolation and run the host contracts.

```bash
python -m pytest --strict-test-levels tests/platforms/test_runtime_boundaries.py
python -m pytest -c tests/ascend/pytest.ini -p tests.level_plugin --strict-test-levels \
  -m 'cpu_test and (l1 or l2 or l3)' tests/ascend
```

On a [prepared A2](../../../../docs/getting_started/installation/npu.md), run
the Ready selection for real operators and async transfers. With the OneRec
model available, also check graph shape changes and dynamic Beam output.

```bash
bash tools/ci/run_native_npu_tests.sh ready
python -m pytest --strict-test-levels --run-slow \
  tests/e2e/test_onerec_public_api_npu.py::test_onerec_npu_graph_shape_switch \
  tests/e2e/test_dynamic_beam_npu.py::test_npu_dynamic_beam_full_model_eager_graph
```
