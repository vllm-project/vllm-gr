# Dependency and version policy

Use the dependency declaration for the affected runtime when updating a
requirement. See the [installation compatibility reference](../getting_started/installation.md#runtime-compatibility)
for supported versions.

## Changing a dependency

| Dependency | Where to declare it |
| --- | --- |
| Required on every target with the same constraint | [Shared requirements](../../requirements/common.txt), included by every device file |
| Specific to a target or with a constraint that varies by platform | The corresponding device file in [requirements/](../../requirements/) |
| Needed to build the package | `[build-system].requires` in [pyproject.toml](../../pyproject.toml) |
| Needed for development or an optional feature | The corresponding extra in `[project.optional-dependencies]` in [pyproject.toml](../../pyproject.toml) |

For example, the default device files require `pandas>=3.0.0`, while the
MLU file pins `pandas==2.3.3` for its vendor runtime. Keep pandas out of the
shared file so each device gets only its own constraint.

Explain non-obvious pins or bounds next to the requirement. When changing a
constraint, verify installation and exercise the affected code on each platform
that uses it. The [installation guides](../getting_started/installation.md)
describe which dependencies the platform environment supplies.

## Runtime compatibility and package versions

When changing the supported vLLM version, update the relevant requirements,
the [built-in runtime pins](../../vllm_gr/platforms/compat.py), the
[installation compatibility reference](../getting_started/installation.md#runtime-compatibility),
and the tests for the affected runtime paths together. Verify and update the
[version-specific CLI dispatch patch](../cli/README.md#enable-gr-dispatch).
The CUDA and Ascend checks and CI compare the exact public vLLM version and
allow a local build suffix. MLU validates the exact Cambricon distribution
build versions because the vendor builds are paired with a specific PyTorch
ABI.

The installed package metadata and `vllm_gr.__version__` must agree. A wheel
built from a source distribution must retain that distribution's version.
A recognized device suffix in that version also selects the requirements.
An explicit `VLLM_GR_TARGET_DEVICE` must match the suffix.
See [setup.py](../../setup.py) and the [Git version helper](../../tools/packaging/git_version.py)
for release tags and version overrides.

## Packaging validation

With the development dependencies installed, run the packaging tests after
changing requirements or version metadata.

```bash
python -m pytest --confcutdir=tests/packaging -q tests/packaging/test_install_metadata.py
```

### Compare CI images

The CUDA (including layered) and native Ascend image jobs upload Buildx
metadata under `results/ci-images/`. Use `containerimage.digest` to identify
the pushed image for the Buildkite commit. For Bake, read the `npu` target.
The registry provenance records the base image reference and resolved digest.
Compare digests even when two builds used the same tag.

Each image contains the inference environment's `pip freeze --all`,
`pip inspect` and `pip check` output. To retrieve them without a GPU or NPU,
pull the image by digest for the target platform, then run the following
commands with `IMAGE` set to that reference.

```bash
id=$(docker create "$IMAGE" /bin/true)
docker cp "$id:/opt/vllm-gr-dependencies" ./dependencies
docker rm "$id"
```

Diff `freeze.txt` between builds, use `inspect.json` to trace dependency
constraints, and review `check.txt` for the [Ascend exception](../getting_started/installation/npu.md#dependency-checking-on-ascend).
The Ascend image also stores the compiled xLLM source revision in
`/opt/ascend-build/xllm-ops-revision`. The separate CPU monitor environment
and packages installed after the image build are outside this snapshot.

### Wheel smoke test

Check the built wheel's dependency metadata and import it outside the
checkout using the target you changed (`cpu`, `cuda`, `mlu`, `musa`, or `npu`).

Run the wheel smoke test in a clean checkout because it replaces existing
build artifacts.

```bash
VLLM_GR_TARGET_DEVICE=cpu ./tools/packaging/run_wheel_smoke_test.sh --python python3
```
