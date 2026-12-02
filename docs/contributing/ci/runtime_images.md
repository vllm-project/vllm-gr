# CI runtime image upgrades

The CUDA and Ascend base-image references live in `ARG BASE_IMAGE` in
`docker/Dockerfile.ci` and `docker/Dockerfile.npu.ci`. The current defaults
remain vLLM 0.30.0 and vLLM-Ascend 0.30.0rc2. No additional image manifest is
maintained. An approved immutable reference can use
`repository:vVERSION@sha256:DIGEST`; the tag must still identify the supported
runtime. The checker validates digest syntax, not registry contents. Until a
real digest is supplied, the existing tag remains mutable.

## Upgrade procedure

1. Update the appropriate Dockerfile base reference and the supported versions
   in `vllm_gr/platforms/compat.py`. Keep `requirements/cuda.txt`, `setup.py`,
   the source version fallback and any packaging tests consistent. Ascend
   also needs a compatible vendor stack and operators rebuilt for its CANN.
2. Run `python -m tools.ci.check_image_runtime config --device all`.
   GitHub static CI runs this without installing Torch or vLLM. A mismatched
   image tag fails before scheduling accelerator tests.
3. Build the images using `.buildkite/common/scripts/build-ci-image.sh`.
   The Dockerfile, runtime checker and compatibility declarations participate
   in dependency-cache identity. Each image records the base package versions
   and installed wheel RECORD fingerprints before dependency installation,
   then verifies that the protected runtime was not replaced during the build.
4. Run Ready and Merge on the intended devices, then the relevant nightly
   accuracy/performance workloads. The Buildkite uploader prepends a runtime
   check to every hardware-preset job, inside the test container. Missing
   records, runtime drift, unavailable devices or missing native imports fail
   before pytest. Check skipped cases as well as job status.

## Verification boundaries

Build checks do not require a device. CUDA device checks require a usable GPU
and the native vLLM extension; Ascend checks require the vendor environment,
a usable NPU and `custom_ops_lib`. Reports include the image reference,
Dockerfile hash, package versions, RECORD fingerprints and device-stage import
origins. RECORD fingerprints identify installed wheel metadata; they are not
an integrity scan of every installed binary. Environment records are stored at
`/opt/vllm-gr-ci-runtime.json` and printed by the verification command.

The GitHub host jobs retain `resolve_runtime.py`'s installed-version and import
origin checks. Resolution additionally validates the matching Dockerfile and
includes it in cache identity. It does not install a vendor NPU stack or make
a host job equivalent to the container. Prepared GHA NPU runtimes must still
be provisioned by their environment owner.

Historical A/B revisions resolve their own declarations and Dockerfile when
present; older revisions without a Dockerfile keep declaration-only resolution.
Keep base and candidate environments isolated. Preserve historical Recall
baselines and accepted thresholds; a runtime upgrade does not recalibrate them.

Host regression tests:

```bash
python -m pytest --strict-test-levels tests/ci/test_image_runtime.py tests/ci/test_ci_runtime.py
```

These tests validate upgrade plumbing. They do not establish kernel correctness,
graph replay, accuracy or performance on either device.
