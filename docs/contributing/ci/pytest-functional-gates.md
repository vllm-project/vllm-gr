# Functional pytest adapters

The adapter runs on a Linux CUDA runner with at least one visible GPU.
Use the GPU assignment provided by the runner or set CUDA_VISIBLE_DEVICES.

The existing Beam driver CLIs remain unchanged. Pytest adds seven separately
reported CUDA cases for checkpoint reload, trie reload, pause/drain and reload
memory, including the existing graph variants. Every driver keeps its own
assertions, tiny-model preparation and result format. A successful child exit
also requires a fresh `result.json` with boolean `passed: true`.

```bash
VLLM_GR_FUNCTIONAL_GATE=1 python -m pytest --run-slow --strict-test-levels \
  tests/e2e/test_beam_functional_gate.py
```

Pytest's temporary directory contains driver logs, generated models and the
driver's result files. Each driver has a one-hour
deadline. Each server has its own process group. The driver stops the group
and waits for live workers to exit before launching another server, even if
the previous leader exited early. On timeout or cancellation the outer gate
gives the driver time to finish server cleanup. Server groups stay in the
driver's private Linux session. If the driver crashes or stalls, the outer
gate stops the remaining groups in that session and checks that they exited.
Without explicit opt-in these CUDA tests skip before
probing devices. They do not add a Buildkite job.

Adapter tests use simulated results and do not establish real accuracy,
reload behavior, graph replay, device memory behavior or performance parity.
