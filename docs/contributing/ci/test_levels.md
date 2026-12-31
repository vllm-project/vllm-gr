# Test levels and platform markers

Classify each pytest case by the **scope of the behavior it checks** (one
level) and **where it can run** (one or more platform markers).

<a id="test-levels-and-ci-selection"></a>

## Validation levels

| Level | Use it for | GR example |
| --- | --- | --- |
| L1 | Fast checks of an isolated rule or public contract | Reject an invalid beam width. |
| L2 | A small, representative execution through a component or device | Compare a CUDA or Ascend kernel with a reference on one small input. |
| L3 | Integration across components or a broader functional matrix | Exercise a model request through the frontend, scheduler, and worker. |
| L4 | Expensive accuracy, performance, or large parameter sweeps | Measure Recall on a fixed dataset or check many attention shapes. |
| L5 | Long-running stability and stress | Check memory growth across repeated model reloads over an extended run. |

Choose the level using both regression risk and execution cost. If a large
matrix tests an important behavior, keep a representative case at a lower
level and classify the remaining cases separately.

## Marking a test

Use the [registered pytest markers](../../../pyproject.toml). A marker can
apply to a module, class, function, or individual parameter.

<a id="test-tiers"></a>

### Platform markers

| Platform marker | When to use it |
| --- | --- |
| `cpu_test` | The case can run without an accelerator. Its Python dependencies and shared fixtures still apply. |
| `gpu_test` | The case exercises CUDA. |
| `npu_test` | The case needs the Ascend runtime or device. |
| `mlu_test` | The case needs the Cambricon runtime or device. |

Use each applicable accelerator marker for a case that can run on multiple platforms.
The markers describe eligibility. Keep an availability check with a test
that must skip when its device is unavailable. In `tests/kernels/` and
`tests/e2e/`, cases with no platform marker default to `gpu_test`. Mark CPU,
Ascend and MLU cases there explicitly. Add `model_test` when weights are
required. The `slow` and `slow_test` markers require `--run-slow`.

Platform-specific test modules use a filename suffix rather than a platform
word in the stem: `test_<function>_<platform>.py`, with suffix `_cpu`, `_gpu`,
`_npu` or `_mlu`. CUDA modules use `_gpu`. A module that contains
only accelerator cases declares that platform marker at module level (for
example `pytestmark = pytest.mark.npu_test`); mixed host-and-device modules
keep `cpu_test` at module level and mark each device case individually.
Modules that run on multiple accelerator platforms keep no platform suffix. A
directory that already carries the platform word, such as `tests/ascend/` or
`tests/mlu/`, is exempt from the filename suffix.

### Host test example

This L1 test checks invalid configuration.

```python
import pytest

from vllm_gr.config import GRConfig


@pytest.mark.l1
@pytest.mark.cpu_test
def test_zero_beam_width_is_rejected():
    with pytest.raises(ValueError, match="beam_max_width"):
        GRConfig(beam_max_width=0)
```

### Parameterized cases

Use an explicit level when all cases of a test have the same scope. If the
level depends on the parameters or a supported pytest option, use the
[level inventory](../../../tests/level_inventory.json). Key the entry by its
pytest node ID without the parameter suffix. Choose one default and make
the exceptions non-overlapping. For example, the
[CUDA attention classification test](../../../tests/ci/test_level_policy.py)
checks that the small cases are L2 and the rest of the matrix is L4. Keep
the entry in sync when moving or renaming the test.

### Hardware selection

Use standard pytest markers for the platform, eligible accelerator models and
minimum card count. For example, add `@pytest.mark.gpu_test`, `@pytest.mark.H100`
and `@pytest.mark.cards_2` to a two-card H100 test. A job can select exactly
those declarations with `-m 'gpu_test and H100 and cards_2'`. Use separate
`pytest.param(..., marks=[...])` entries when platforms need different counts.
For example, mark a two-card Ascend variant with `npu_test`, `A3` and `cards_2`.
Use just `npu_test` when any Ascend device can run the case.

CUDA targets are L20, A100, H800, H100, L4 and B200. Ascend targets are A2, A3
and A5. Lowercase `l4` selects a test level. Uppercase `L4` selects a GPU model.
On the allocated runner, this command includes host, generic CUDA and H100
tests at levels L1 through L3:

```bash
python -m pytest tests --test-hardware=cuda:H100 -m 'l1 or l2 or l3'
```

Use `--test-hardware=npu:A3` for an A3 runner or `--test-hardware=host` for
host-only tests. Set device visibility to the allocated cards: during setup
every visible device must match the explicit target. A wrong target stops
the run with a usage error in serial pytest. Under xdist the worker reports
a setup failure before stopping. An insufficient card count skips the case. With plain `-m`,
unavailable model- or card-marked cases skip. Collection and cases skipped by
pytest do not probe accelerators. A card count without a model or explicit
target also accepts unlisted devices of the requested platform.

For cases marked with both `gpu_test` and `npu_test` and a model or card
requirement, use `--test-hardware` or set `VLLM_GR_TARGET_DEVICE=cuda` or
`npu`. Preflight checks only the selected backend. The explicit option sets
`VLLM_GR_TARGET_DEVICE` before shared fixtures initialize. Pytest restores the
original environment when the invocation ends. Use this value when choosing
the runtime in the test, or split the case by platform.

Pass the accelerator target directly to the level runner so it can select
the suite before building the marker filter. It rejects a conflicting
`VLLM_GR_TARGET_DEVICE`. The plugin also checks that the final target from
`PYTEST_ADDOPTS` or an `@args` file matches the runner's selection. Direct
pytest invocations still give the explicit target precedence.

Each model marker requires its platform marker. Pytest checks this after
applying directory defaults and before filtering by `-m`, even during
collection-only runs. Device probes still run only at test setup.

The native Ascend source runners load the hardware plugin. The L3 wheel
runner stages the selector and installed-runtime test module in its temporary
directory so spawned workers can import the extensions without adding the
checkout to the import path. When
invoking pytest directly with the standalone configuration, load the
plugin explicitly.

```bash
python -m pytest -c tests/ascend/pytest.ini -p tests.level_plugin \
  -p tests.hardware_plugin tests/ascend --test-hardware=npu:A2
```

Existing `mlu_test` cases retain their platform selection with `-m`.
The model and count options here apply to CUDA and Ascend.

## Running by level

In a prepared development environment, run these commands from the repository
root. The first checks that each collected case in the selected module has exactly
one level. The second runs that module's L1 host tests.

```bash
python -m pytest --collect-only --strict-test-levels tests/ci/test_level_policy.py
python -m pytest --strict-test-levels -m 'l1 and cpu_test' tests/ci/test_level_policy.py
```

To run a level across the suite on CUDA, Ascend, or MLU, use the
[local runner guide](local_runner.md) and the [level runner](../../../tools/ci/run_test_level.sh).

## PR static marker check

Static checks inspect changed test declarations with
`python tools/ci/check_test_markers.py --base <base-sha>` without importing
test modules. Module, class, function and literal parameter marks are supported,
as are directory GPU defaults and level inventory entries. Computed marks,
dynamic test generation, and parameter-rule evaluation still require pytest
collection with `--strict-test-levels`; the static check does not replace it.
